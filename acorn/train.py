"""
acorn.train — 训练引擎 (L4 编排层)
====================================
v0.2:
  - batch 梯度取平均（修复 v0.1 逐样本累加未归一的偏差）
  - 全局范数梯度裁剪（max_grad_norm）
  - warmup + 余弦退火学习率调度
  - LoRA：model.adapters 存在时优化器自动切换为「适配器参数」，
    冻结基座不进优化器、不进反向图（autograd.requires_grad 机制）
"""
from __future__ import annotations

import math
import random
import time

from . import _autograd as ag
from . import _ops as ops
from .model import TinyGPT, TinyGPTConfig

# 内置品牌语料（字符级，重复以提供足够采样窗口）
CORPUS_TEXT = (
    "Acorn: big models, tiny footprint. "
    "The acorn framework runs giants in your pocket. "
    "Small seed, mighty oak. Train it, pack it, run it anywhere. "
) * 10


class AdamW:
    """AdamW 优化器（解耦权重衰减）。自动跳过 requires_grad=False 的参数。"""

    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = [p for p in params if getattr(p, "requires_grad", True)]
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.m = [ops.zeros_like_data(p.data) for p in self.params]
        self.v = [ops.zeros_like_data(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for i, p in enumerate(self.params):
            g = p.grad
            if g is None:
                continue
            # m = b1*m + (1-b1)*g ; v = b2*v + (1-b2)*g^2 （原地）
            ops.imul_scalar(self.m[i], b1)
            ops.iadd(self.m[i], ops.scale(g, 1.0 - b1))
            ops.imul_scalar(self.v[i], b2)
            ops.iadd(self.v[i], ops.scale(ops.emul(g, g), 1.0 - b2))
            mhat = ops.scale(self.m[i], 1.0 / bc1)
            vhat = ops.scale(self.v[i], 1.0 / bc2)
            denom = ops.add_scalar_e(ops.sqrt_e(vhat), self.eps)
            update = ops.scale(ops.div_e(mhat, denom), -self.lr)
            ops.imul_scalar(p.data, 1.0 - self.lr * self.wd)  # decoupled wd
            ops.iadd(p.data, update)


def _lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    """warmup 线性升温 -> 余弦退火到 10% 基准。"""
    if total <= 1:
        return base_lr
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))


def _get_batch(ids, batch_size: int, ctx: int, rng: random.Random):
    """随机切 batch：返回 (inputs, targets)，各 (batch, ctx)。"""
    xs, ys = [], []
    n = len(ids)
    for _ in range(batch_size):
        start = rng.randrange(0, n - ctx - 1)
        seq = ids[start:start + ctx + 1]
        xs.append(seq[:-1])
        ys.append(seq[1:])
    return xs, ys


def train(model: TinyGPT = None, corpus: str = None, steps: int = 80, lr: float = 3e-3,
          batch_size: int = 12, ctx: int = 48, seed: int = 0, verbose: bool = True,
          config: TinyGPTConfig = None, warmup: int = 10, max_grad_norm: float = 1.0,
          lr_schedule: bool = True) -> TinyGPT:
    """训练 TinyGPT（全参或 LoRA）。

    参数:
        model:          可传入已有模型续训 / 已注入 LoRA 的模型；默认新建
        corpus:         训练文本；默认内置品牌语料
        steps:          优化步数（纯 Python 后端建议 <=100；NumPy 可随意）
        warmup:         线性升温步数
        max_grad_norm:  全局梯度范数上限（<=0 关闭裁剪）
        lr_schedule:    False 时使用恒定 lr
    返回:
        训练后的 TinyGPT
    """
    text = corpus if corpus is not None else CORPUS_TEXT
    if model is None:
        model = TinyGPT(config or TinyGPTConfig(vocab_size=len(set(text)), ctx=ctx),
                        seed=seed)
    if model.stoi is None:
        # 词表只在首次构建：与模型 embedding 形状绑定。
        # 换语料训练（含 LoRA 微调）保留原词表，未登录字符按 unk=0 编码。
        model.build_tokenizer(text)
    ids = model.encode(text)

    # LoRA 模式：优化器只拿适配器参数；否则拿全部可训练参数
    if getattr(model, "adapters", None):
        from .lora import lora_parameters
        opt_params = lora_parameters(model)
    else:
        opt_params = model.trainable_parameters()

    rng = random.Random(seed + 1)
    opt = AdamW(opt_params, lr=lr)
    t0 = time.time()
    for step in range(steps):
        if lr_schedule:
            opt.lr = _lr_at(step, steps, lr, warmup)
        xb, yb = _get_batch(ids, batch_size, ctx, rng)
        opt.zero_grad()
        losses = []
        for x, y in zip(xb, yb):
            loss = model.loss(x, y)
            ag.backward(loss)
            losses.append(float(loss.data if isinstance(loss, ag.Node) else loss))
        # batch 梯度平均（v0.1 未归一，等效放大 batch_size 倍学习率）
        for p in opt.params:
            if p.grad is not None:
                ops.imul_scalar(p.grad, 1.0 / batch_size)
        # 全局范数裁剪
        if max_grad_norm and max_grad_norm > 0:
            gnorm = math.sqrt(sum(ops.sq_sum(p.grad) for p in opt.params
                                  if p.grad is not None))
            if gnorm > max_grad_norm:
                clip = max_grad_norm / (gnorm + 1e-12)
                for p in opt.params:
                    if p.grad is not None:
                        ops.imul_scalar(p.grad, clip)
        opt.step()
        if verbose and (step % 10 == 0 or step == steps - 1):
            avg = sum(losses) / len(losses)
            elapsed = time.time() - t0
            backend = "numpy" if ops.HAS_NUMPY else "pure-python"
            mode = "lora" if getattr(model, "adapters", None) else "full"
            print(f"  [acorn] step {step:4d}/{steps}  loss {avg:.4f}  "
                  f"lr {opt.lr:.2e}  ({elapsed:.1f}s, {backend}, {mode})")
    return model
