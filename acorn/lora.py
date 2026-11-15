"""
acorn.lora — LoRA 轻训练 (M2-2.1 的种子实现)
===============================================
把 "消费级设备微调大模型" 的路径打通到 TinyGPT 级：

    base = acorn.train(steps=200)             # 1. 全参训练基座
    acorn.pack(base, "base.acorn")            # 2. 量化存盘
    m = acorn.to_trainable(acorn.load(...))   # 3. 包回可训练
    acorn.lora.inject(m, rank=8)              # 4. 冻结基座 + 注入低秩适配器
    acorn.train(model=m, corpus=NEW, steps=50)# 5. 只训练 ~2% 参数
    acorn.lora.merge(m)                       # 6. 合并回稠密权重 -> 可 pack

机制: autograd 的 requires_grad=False 让冻结基座自动退化为数值路径，
反向图只经过适配器分支 —— 无需任何手工裁剪。
"""
from __future__ import annotations

import random

from . import _autograd as ag
from . import _ops as ops
from .model import TinyGPT

# 默认适配的投影层（LoRA 惯例：只挂方阵投影，不动 norm/bias/embedding）
DEFAULT_TARGETS = ("wq", "wk", "wv", "w1", "w2")


def inject_lora(model: TinyGPT, rank: int = 8, alpha: float = 16.0,
                targets=DEFAULT_TARGETS, seed: int = 0) -> TinyGPT:
    """冻结基座并注入 LoRA 适配器（就地修改，返回同一 model）。

    适配器形状: W'(in,out) = W + (alpha/rank) * B(in,r) @ A(r,out)
    初始化: A ~ N(0, 0.01), B = 0  =>  注入瞬间前向与基座严格一致。
    """
    rng = random.Random(seed)
    for node in model.params.values():
        node.requires_grad = False

    adapters = {}
    for name, node in model.params.items():
        if not any(name.startswith(t) for t in targets):
            continue
        shp = ops.shape(node.data)                       # (in, out)
        in_dim, out_dim = shp[0], shp[1]
        A = ag.Node(ops.randn(rank, out_dim, rng, 0.01))  # (r, out)
        B = ag.Node(ops.zeros(in_dim, rank))              # (in, r) 零初始化
        adapters[name] = (A, B, alpha)
    model.adapters = adapters
    model.lora_rank = rank
    model.lora_alpha = alpha
    return model


def lora_parameters(model: TinyGPT):
    """适配器参数节点列表（喂给优化器）。"""
    if not model.adapters:
        raise RuntimeError("模型未注入 LoRA（先调用 inject_lora）")
    out = []
    for A, B, _ in model.adapters.values():
        out.append(A)
        out.append(B)
    return out


def merge_lora(model: TinyGPT) -> TinyGPT:
    """把适配器合并进基座权重（就地），恢复为普通全参模型。

    合并后模型可直接 acorn.pack() 打包，或继续全参训练。
    """
    if not model.adapters:
        return model
    scale = model.lora_alpha / max(model.lora_rank, 1)
    for name, (A, B, _alpha) in model.adapters.items():
        node = model.params[name]
        delta = ops.scale(ops.matmul(B.data, A.data), scale)   # (in, out)
        node.data = ops.add(node.data, delta)
        node.requires_grad = True
    model.adapters = None
    model.lora_rank = 0
    model.lora_alpha = 0.0
    return model


def stats(model: TinyGPT) -> dict:
    """LoRA 统计（可训练占比等）。"""
    base_total = model.num_params()
    if model.adapters:
        lora_total = sum(ops.numel(A.data) + ops.numel(B.data)
                         for A, B, _ in model.adapters.values())
    else:
        lora_total = base_total
    return {
        "base_params": base_total,
        "lora_params": lora_total,
        "trainable_ratio": lora_total / max(base_total, 1),
        "rank": model.lora_rank,
        "adapters": len(model.adapters) if model.adapters else 0,
    }
