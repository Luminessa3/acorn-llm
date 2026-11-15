"""
acorn.llama_train — 真实模型的 LoRA 微调（训推一体的最后一块）
================================================================
为什么不用现成的 autograd 路径（此前是 TinyGPT 专用）:
  真实模型(.acorn)的权重是 **int4 压缩态**, 且形状是 AcornPack 块布局
  (in, out), 与 HF 的 (out, in) 相反。本模块把两者对齐后:
    1. 反量化成 fp32 numpy（训练时用; 结果再量化回 int4）
    2. 用 acorn._autograd 的可微算子拼出 LLaMA/Qwen 前向
    3. LoRA: 只训 A/B 两个小矩阵, 基座冻结(不进反向图)
    4. 训练完 **合并回稠密权重 -> 重新量化 -> 写回 .acorn**
       => 输出文件是**独立完整**的模型, 可直接 acorn chat / serve（训推一体）

流程:
    acorn lora --model base.acorn --corpus data.txt --steps 100 --out tuned.acorn
"""
from __future__ import annotations

import math
import random

from . import _autograd as ag
from . import _ops as ops

__all__ = ["LlamaLoRA", "train_lora", "dequantize_model", "save_tuned"]

# LoRA 目标层(AcornPack 融合命名)
LLAMA_TARGETS = (
    "self_attn.qkv_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_up_proj.weight",
    "mlp.down_proj.weight",
)


def dequantize_model(tensors: dict):
    """{name: Int4Tensor|ndarray} -> {name: fp32 ndarray}（块布局保持 (in,out)）。"""
    out = {}
    for name, t in tensors.items():
        if hasattr(t, "dequantize"):
            out[name] = ops.asarray_f32(t.dequantize())
        else:
            out[name] = ops.asarray_f32(t)
    return out


class LlamaLoRA:
    """真实模型的 LoRA 训练器（基座冻结，只训适配器）。"""

    def __init__(self, cfg: dict, tensors: dict, targets=LLAMA_TARGETS,
                 rank: int = 8, alpha: float = 16.0, seed: int = 0):
        self.cfg = cfg
        self.W = dequantize_model(tensors)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / max(rank, 1)
        self.targets = targets
        self.n_heads = cfg["n_heads"]
        self.n_kv = cfg.get("n_kv_heads", cfg["n_heads"])
        self.n_layers = cfg["n_layers"]
        self.head_dim = cfg.get("head_dim") or (cfg["d_model"] // cfg["n_heads"])
        self.inter = cfg["ffn_dim"]
        self.eps = cfg.get("rms_eps", 1e-6)
        self.rng = random.Random(seed)
        # 记录每个张量【原有的 int4 分组大小】—— 训完重新量化必须沿用,
        # 否则基座是 g=128 而重重量化成 g=256 -> 质量悄悄下降
        self.groups = {name: int(getattr(t, "group", 0) or 0)
                       for name, t in tensors.items()}
        # LoRA 适配器: A (r,out), B (in,r) 零初始化 -> 注入瞬间前向与基座一致
        self.adapters = {}
        for name, W in self.W.items():
            if not any(t in name for t in targets):
                continue
            if len(ops.shape(W)) != 2:
                continue
            in_dim, out_dim = ops.shape(W)
            A = ag.Node(ops.randn(rank, out_dim, self.rng, 0.01))
            B = ag.Node(ops.zeros(in_dim, rank))
            self.adapters[name] = (A, B)

    # ---------------- 参数 ----------------
    def parameters(self):
        out = []
        for A, B in self.adapters.values():
            out.append(A)
            out.append(B)
        return out

    def trainable_ratio(self):
        base = sum(ops.numel(v) for v in self.W.values())
        lora = sum(ops.numel(A.data) + ops.numel(B.data)
                   for A, B in self.adapters.values())
        return (base, lora, lora / max(base, 1))

    # ---------------- 前向 ----------------
    def _lin(self, x, name):
        """x @ W (+ LoRA 分支)。基座是冻结 numpy, 只有适配器进反向图。"""
        W = self.W.get(name)
        if W is None:
            return None
        y = ag.matmul(x, W) if isinstance(x, ag.Node) else ops.matmul(x, W)
        ad = self.adapters.get(name)
        if ad is not None:
            A, B = ad
            xa = ag.matmul(x, B)          # (n, r)
            xa = ag.scale(xa, self.scale)
            delta = ag.matmul(xa, A)       # (n, out)
            y = ag.add(y, delta)           # 混合(数值, Node) 也能构图
        return y

    def _rope_heads(self, x, n_heads):
        """x (n, n_heads*hd) -> 逐头 rope 后拼接。"""
        hd = self.head_dim
        n = x.data.shape[0] if hasattr(x, "data") else len(x)
        parts = []
        pos = list(range(n))
        for h in range(n_heads):
            seg = ag.slice_cols(x, h * hd, hd)
            parts.append(ag.rope(seg, pos, hd, style="half"))
        return ag.concat_cols(parts)

    def forward(self, ids):
        """ids: token id 列表 -> logits (n, V) Node"""
        # 注意: AcornPack 里 embed_tokens 是 (d, V)(块布局), 查表要按 token 行取
        #      -> 用转置视图 (V, d); 输出头则直接用 (d, V) 做 x @ W
        emb = self.W["model.embed_tokens.weight"]     # (d, V)
        emb_t = emb.T                                  # (V, d) 视图
        x = ag.index_rows(emb_t, list(ids))            # (n, d)
        H, KVH, hd = self.n_heads, self.n_kv, self.head_dim
        n_rep = H // KVH
        dq, dk = H * hd, KVH * hd
        for li in range(self.n_layers):
            pre = f"model.layers.{li}."
            h = ag.rms_norm(x, self.W[pre + "input_layernorm.weight"],
                            eps=self.eps)
            qkv = self._lin(h, pre + "self_attn.qkv_proj.weight")
            q = ag.slice_cols(qkv, 0, dq)
            k = ag.slice_cols(qkv, dq, dk)
            v = ag.slice_cols(qkv, dq + dk, dk)
            q = self._rope_heads(q, H)
            k = self._rope_heads(k, KVH)
            # 逐 KV 头分组注意力
            ctxs = []
            for g in range(KVH):
                kg = ag.slice_cols(k, g * hd, hd)
                vg = ag.slice_cols(v, g * hd, hd)
                for r in range(n_rep):
                    qh = ag.slice_cols(q, (g * n_rep + r) * hd, hd)
                    scores = ag.matmul(qh, ag.transpose(kg))       # (n,n)
                    scores = ag.scale(scores, 1.0 / math.sqrt(hd))
                    scores = ag.causal_mask(scores)
                    probs = ag.softmax_rows(scores)
                    ctxs.append(ag.matmul(probs, vg))              # (n,hd)
            ctx = ag.concat_cols(ctxs)
            attn = self._lin(ctx, pre + "self_attn.o_proj.weight")
            x = ag.add(x, attn)
            # MLP
            h2 = ag.rms_norm(x, self.W[pre + "post_attention_layernorm.weight"],
                             eps=self.eps)
            gu = self._lin(h2, pre + "mlp.gate_up_proj.weight")
            gate = ag.slice_cols(gu, 0, self.inter)
            up = ag.slice_cols(gu, self.inter, self.inter)
            act = ag.emul(ag.silu(gate), up)
            mlp = self._lin(act, pre + "mlp.down_proj.weight")
            x = ag.add(x, mlp)
        xf = ag.rms_norm(x, self.W["model.norm.weight"], eps=self.eps)
        head = self.W.get("lm_head.weight")
        if head is None:
            head = self.W["model.embed_tokens.weight"]   # (d, V) 直接用
        return ag.matmul(xf, head)

    def loss(self, ids, targets):
        logits = self.forward(ids)
        return ag.cross_entropy(logits, targets)

    # ---------------- 合并 ----------------
    def merge(self):
        """把 LoRA 合并进稠密权重（返回新的权重 dict）。"""
        out = {k: (v.copy() if hasattr(v, "copy") else v)
               for k, v in self.W.items()}
        for name, (A, B) in self.adapters.items():
            if name not in out:
                continue
            delta = ops.scale(ops.matmul(B.data, A.data), self.scale)  # (in,out)
            out[name] = ops.add(out[name], delta)
        return out


# --------------------------------------------------------------------------
# 写盘: 合并后的权重 -> 重新量化 -> 独立完整的 .acorn
# --------------------------------------------------------------------------

def save_tuned(path, merged, groups, cfg, vocab, tokenizer_bytes=None):
    """把合并后的权重重新量化并写成【独立完整】的 .acorn（训推一体）。

    关键: 沿用基座原有的 int4 分组大小(groups), 不重新按维度猜 ——
    否则基座 g=128 会被重重量化成 g=256, 质量悄悄下降(用户看不出问题)。
    """
    from .pack import save_acorn, quantize_int4_blocks
    specs = []
    for name, W in merged.items():
        arr = ops.asarray_f32(W)
        if len(arr.shape) == 2:
            g = int(groups.get(name, 0) or 0)
            if not (0 < g < arr.shape[0]):
                g = 0
            packed, scales = quantize_int4_blocks(arr, group=g)
            specs.append({"name": name, "dtype": "int4",
                          "shape": [arr.shape[0], arr.shape[1]],
                          "data": packed, "scales": scales,
                          "layout": "blocks", "group": g,
                          # 嵌入表要能按 token 查行(否则加载报"不支持 gather")
                          "gatherable": name.endswith("embed_tokens.weight")})
        else:
            specs.append({"name": name, "dtype": "fp32",
                          "shape": list(arr.shape),
                          "data": arr.tobytes(), "scales": None})
    return save_acorn(path, cfg, specs, vocab, tokenizer_bytes=tokenizer_bytes)


# --------------------------------------------------------------------------
# 训练循环
# --------------------------------------------------------------------------

def _batch_from_ids(ids, batch_size, ctx, rng):
    """从 token 序列里切一个 (输入, 目标) 对。"""
    if len(ids) < 2:
        return None, None
    start = rng.randrange(0, max(1, len(ids) - ctx - 1))
    chunk = ids[start:start + ctx + 1]
    if len(chunk) < 2:
        return None, None
    return chunk[:-1], chunk[1:]


def train_lora(model_path, corpus_path=None, steps=60, lr=3e-4, rank=8,
               alpha=16.0, ctx=32, batch_size=1, seed=0, verbose=True,
               targets=LLAMA_TARGETS, progress=None):
    """对 .acorn 真实模型做 LoRA 微调, 返回 (合并后的权重 dict, 统计)。

    模型以 int4 压缩态存放: 训练时反量化到 fp32, 训完合并再量化回 int4。
    """
    from .pack import load_acorn_full
    import json
    import os

    full = load_acorn_full(model_path)
    cfg = full["config"]
    tensors = full["tensors"]
    vocab = full["vocab"]
    tokenizer_bytes = full.get("tokenizer_bytes")
    trainer = LlamaLoRA(cfg, tensors, targets=targets, rank=rank, alpha=alpha,
                        seed=seed)
    base, lora, ratio = trainer.trainable_ratio()
    if verbose:
        print(f"[lora] 基座 {base/1e6:.1f}M 参数 | 适配器 {lora/1e3:.1f}K "
              f"({ratio*100:.3f}%) | rank={rank} alpha={alpha}")

    # 语料 -> token id
    ids = []
    if corpus_path:
        from .tokenizer import load_tokenizer
        tok_path = os.path.join(os.path.dirname(os.path.abspath(model_path)),
                                "tokenizer.json")
        if os.path.exists(tok_path):
            tok = load_tokenizer(tok_path)
        elif tokenizer_bytes:
            # 模型包里内嵌了 tokenizer(单文件模型) —— 直接用内嵌的
            from .tokenizer import load_tokenizer_bytes
            tok = load_tokenizer_bytes(tokenizer_bytes)
        else:
            raise SystemExit(f"找不到 tokenizer.json(与模型同目录): {tok_path}")
        with open(corpus_path, "r", encoding="utf-8") as f:
            text = f.read()
        ids = list(tok.encode(text, allow_special=True))
        if verbose:
            print(f"[lora] 语料 {len(ids)} tokens")
    if len(ids) < 8:
        raise SystemExit("语料太短(至少 8 个 token)")

    from .train import AdamW
    opt = AdamW(trainer.parameters(), lr=lr)
    rng = random.Random(seed)
    losses = []
    for st in range(steps):
        xin, tgt = _batch_from_ids(ids, batch_size, ctx, rng)
        if xin is None:
            continue
        node = trainer.loss(xin, tgt)
        val = float(ops.scalar(node.data)) if hasattr(ops, "scalar") else \
            float(node.data)
        losses.append(val)
        node.grad = None
        ag.backward(node)
        opt.step()
        if verbose and (st % max(1, steps // 10) == 0 or st == steps - 1):
            msg = (f"[lora] step {st+1}/{steps} loss={val:.4f}"
                   + (f" (avg {sum(losses[-10:])/len(losses[-10:]):.4f})"
                      if len(losses) >= 2 else ""))
            print(msg, flush=True)
            if progress:
                progress(st + 1, steps, val)
    merged = trainer.merge()
    stats = {
        "steps": steps, "rank": rank, "alpha": alpha,
        "base_params": base, "lora_params": lora,
        "trainable_ratio": ratio,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_curve": losses,
        "groups": trainer.groups,          # 重新量化要沿用基座分组
        "tokenizer_bytes": tokenizer_bytes,
    }
    return merged, stats, cfg, vocab
