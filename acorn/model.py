"""
acorn.model — TinyGPT 参考模型 (L4 编排层的参考架构)
=====================================================
架构: Embedding -> N x [RMSNorm -> RoPE-CausalMHQA -> +] -> [RMSNorm -> MLP -> +]
      -> RMSNorm -> Head(weight-tying)

v0.2:
  - RoPE 旋转位置编码（use_rope, 默认开启；旧 .acorn 无此键时自动关闭）
  - forward_infer(): KV Cache 数值前向 —— prefill / 增量 decode 共用一条
    路径，每 token 只算新的一行（RUNTIME_PLAN §8 推理主循环的种子实现）
  - _proj(): LoRA 注入点 —— adapters 挂载后自动走 W + BA 路径，
    冻结基座由 autograd 的 requires_grad 机制跳过反传
"""
from __future__ import annotations

import math
import random

from . import _autograd as ag
from . import _ops as ops

if ops.HAS_NUMPY:
    import numpy as _np


class TinyGPTConfig:
    def __init__(self, vocab_size, d_model=64, n_layers=2, n_heads=4, ctx=64,
                 use_rope=True):
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ctx = ctx
        self.use_rope = use_rope

    def to_dict(self):
        return {
            "vocab_size": self.vocab_size, "d_model": self.d_model,
            "n_layers": self.n_layers, "n_heads": self.n_heads, "ctx": self.ctx,
            "use_rope": self.use_rope,
        }

    @classmethod
    def from_dict(cls, d):
        # 旧版 .acorn 无 use_rope 键 -> False，保持行为兼容
        return cls(d["vocab_size"], d["d_model"], d["n_layers"], d["n_heads"], d["ctx"],
                   use_rope=d.get("use_rope", False))


class TinyGPT:
    """微型 GPT。参数均为标量 Node（训练）或 plain 数据（推理）。"""

    def __init__(self, config: TinyGPTConfig, seed: int = 0):
        self.config = config
        rng = random.Random(seed)
        V, d = config.vocab_size, config.d_model
        H, hd = config.n_heads, config.head_dim
        fd = 4 * d  # MLP 隐藏维（4x 扩展）

        def xavier(rows, cols, gain=1.0):
            return ops.randn(rows, cols, rng, gain / math.sqrt(cols))

        p = {}
        p["w_emb"] = ag.Node(ops.randn(V, d, rng, 0.1))
        for l in range(config.n_layers):
            p[f"ln1_{l}"] = ag.Node([1.0] * d if not ops.HAS_NUMPY else _np.ones(d))
            p[f"ln2_{l}"] = ag.Node([1.0] * d if not ops.HAS_NUMPY else _np.ones(d))
            for h in range(H):
                p[f"wq_{l}_{h}"] = ag.Node(xavier(d, hd))
                p[f"wk_{l}_{h}"] = ag.Node(xavier(d, hd))
                p[f"wv_{l}_{h}"] = ag.Node(xavier(d, hd))
            # 残差分支输出投影额外缩小（稳定早期训练，GPT-2 惯例）
            p[f"wo_{l}"] = ag.Node(xavier(H * hd, d, gain=0.5 / math.sqrt(2 * config.n_layers)))
            p[f"w1_{l}"] = ag.Node(xavier(d, fd))
            p[f"b1_{l}"] = ag.Node([0.0] * fd if not ops.HAS_NUMPY else _np.zeros(fd))
            p[f"w2_{l}"] = ag.Node(xavier(fd, d, gain=0.5 / math.sqrt(2 * config.n_layers)))
            p[f"b2_{l}"] = ag.Node([0.0] * d if not ops.HAS_NUMPY else _np.zeros(d))
        p["ln_f"] = ag.Node([1.0] * d if not ops.HAS_NUMPY else _np.ones(d))
        self.params = p

        # LoRA 状态（lora.inject_lora 填充；None = 普通全参模式）
        self.adapters = None
        self.lora_rank = 0
        self.lora_alpha = 0.0

        # tokenizer 接口（由 train() 或调用方填充）
        self.stoi = None  # dict str->int
        self.itos = None  # list[str]

    # ------------------------------------------------------------------

    def parameters(self):
        """全部参数节点（含冻结节点——优化器会自行过滤 requires_grad）。"""
        return list(self.params.values())

    def trainable_parameters(self):
        return [n for n in self.params.values() if n.requires_grad]

    def num_params(self) -> int:
        return sum(ops.numel(v.data if isinstance(v, ag.Node) else v) for v in self.params.values())

    def num_trainable_params(self) -> int:
        if not self.adapters:
            return self.num_params()
        total = 0
        for name, node in self.params.items():
            if node.requires_grad:
                total += ops.numel(node.data)
        # adapters 的 A/B 不在 params 里，单算
        total += sum(ops.numel(A.data) + ops.numel(B.data)
                     for A, B, _ in self.adapters.values())
        return total

    # ------------------------------------------------------------------
    # 投影（LoRA 注入点）
    # ------------------------------------------------------------------

    def _proj(self, x, name, p):
        """x @ W；若挂载了 adapter 且走训练图（p is self.params），用 W + BA。"""
        w = p[name]
        if self.adapters and name in self.adapters and p is self.params:
            A, B, _alpha = self.adapters[name]
            delta = ag.matmul(B, A)                      # (in, out)
            scale = self.lora_alpha / max(self.lora_rank, 1)
            w = ag.add(w, ag.scale(delta, scale))
        return ag.matmul(x, w)

    # ------------------------------------------------------------------
    # 训练前向（autograd 图 / 纯数值双用）
    # ------------------------------------------------------------------

    def _attention(self, x, l, p, positions):
        """多头因果自注意力。x: (n, d) -> (n, d)"""
        H = self.config.n_heads
        hd = self.config.head_dim
        outs = []
        for h in range(H):
            q = self._proj(x, f"wq_{l}_{h}", p)          # (n, hd)
            k = self._proj(x, f"wk_{l}_{h}", p)
            v = self._proj(x, f"wv_{l}_{h}", p)
            if self.config.use_rope:
                q = ag.rope(q, positions, hd)
                k = ag.rope(k, positions, hd)
            s = ag.matmul(q, ag.transpose(k))            # (n, n)
            s = ag.scale(s, 1.0 / math.sqrt(hd))
            s = ag.causal_mask(s)
            probs = ag.softmax_rows(s)
            outs.append(ag.matmul(probs, v))             # (n, hd)
        cat = ag.concat_cols(outs)                       # (n, H*hd)
        return self._proj(cat, f"wo_{l}", p)             # (n, d)

    def _mlp(self, x, l, p):
        h = self._proj(x, f"w1_{l}", p)                  # (n, 4d)
        h = ag.add_row(h, p[f"b1_{l}"])
        h = ag.gelu(h)
        h = self._proj(h, f"w2_{l}", p)                  # (n, d)
        return ag.add_row(h, p[f"b2_{l}"])

    def forward(self, idx, params=None):
        """全序列前向（训练 / 无 cache 推理）。idx: list[int] -> logits (n, V)。"""
        p = self.params if params is None else params
        positions = list(range(len(idx)))
        x = ag.index_rows(p["w_emb"], idx)               # (n, d) embedding
        for l in range(self.config.n_layers):
            h = ag.rms_norm(x, p[f"ln1_{l}"])
            x = ag.add(x, self._attention(h, l, p, positions))  # residual
            h = ag.rms_norm(x, p[f"ln2_{l}"])
            x = ag.add(x, self._mlp(h, l, p))            # residual
        x = ag.rms_norm(x, p["ln_f"])
        # weight tying: logits = x @ w_emb^T
        #   训练/float 路径: w_emb 是 (V, d) -> 显式转置
        #   int4 路径: w_emb 以 (d, V) 存储, 块 = token 行, x @ M 即 x @ E^T
        w = p["w_emb"]
        if getattr(w, "is_int4", False):
            return ag.matmul(x, w)                     # (n, V)
        return ag.matmul(x, ag.transpose(w))            # (n, V)

    def loss(self, idx, targets, params=None):
        logits = self.forward(idx, params)
        return ag.cross_entropy(logits, targets)

    # ------------------------------------------------------------------
    # 推理前向（KV Cache）：prefill 与增量 decode 共用
    # ------------------------------------------------------------------

    def new_cache(self):
        """预分配 KV 缓存：{layer}{head} -> (ctx, hd) 两个。"""
        cfg = self.config
        k = {(l, h): ops.zeros(cfg.ctx, cfg.head_dim)
             for l in range(cfg.n_layers) for h in range(cfg.n_heads)}
        v = {(l, h): ops.zeros(cfg.ctx, cfg.head_dim)
             for l in range(cfg.n_layers) for h in range(cfg.n_heads)}
        return {"len": 0, "k": k, "v": v, "ctx": cfg.ctx}

    def forward_infer(self, ids, cache=None):
        """数值前向（带 KV Cache）。ids: list[int]。

        - cache=None: prefill —— 全序列并行填 cache，块因果 mask
        - cache 给定: 增量 —— 通常传 [last_token]，只算一行
        返回 (logits (V,), cache)。logits 仅为最后一个 token。
        """
        # 数值路径：参数统一解包为 plain 数据（兼容 Node 参数的模型）。
        # 注意: LoRA 模型推理前请先 lora.merge_lora()（adapter 不在此路径生效）
        p = {name: (node.data if isinstance(node, ag.Node) else node)
             for name, node in self.params.items()}
        cfg = self.config
        hd = cfg.head_dim
        if cache is None:
            cache = self.new_cache()
        pos = cache["len"]
        n = len(ids)
        assert pos + n <= cfg.ctx, f"上下文溢出: {pos + n} > {cfg.ctx}（请滑窗重 prefill）"
        positions = list(range(pos, pos + n))

        x = ag.index_rows(p["w_emb"], ids)               # (n, d)
        for l in range(cfg.n_layers):
            h = ag.rms_norm(x, p[f"ln1_{l}"])
            outs = []
            for hh in range(cfg.n_heads):
                q = ag.matmul(h, p[f"wq_{l}_{hh}"])      # (n, hd)
                k = ag.matmul(h, p[f"wk_{l}_{hh}"])
                v = ag.matmul(h, p[f"wv_{l}_{hh}"])
                if cfg.use_rope:
                    q = ag.rope(q, positions, hd)
                    k = ag.rope(k, positions, hd)
                kc, vc = cache["k"][(l, hh)], cache["v"][(l, hh)]
                kc[pos:pos + n] = k                      # 写入本批
                vc[pos:pos + n] = v
                m = pos + n
                s = ag.matmul(q, ag.transpose(kc[:m]))   # (n, m)
                s = ag.scale(s, 1.0 / math.sqrt(hd))
                s = ag.add(s, ops.block_causal(n, pos, m))
                probs = ag.softmax_rows(s)
                outs.append(ag.matmul(probs, vc[:m]))    # (n, hd)
            x = ag.add(x, ag.matmul(ag.concat_cols(outs), p[f"wo_{l}"]))
            h2 = ag.rms_norm(x, p[f"ln2_{l}"])
            x = ag.add(x, self._mlp(h2, l, p))
        xl = x[-1:]                                      # 只取最后一个 token
        xl = ag.rms_norm(xl, p["ln_f"])
        w = p["w_emb"]
        if getattr(w, "is_int4", False):
            logits = ag.matmul(xl, w)                    # (1, V)
        else:
            logits = ag.matmul(xl, ag.transpose(w))       # (1, V)
        cache["len"] = pos + n
        return logits[0], cache

    # ------------------------------------------------------------------
    # 字符级 tokenizer（种子实现）
    # ------------------------------------------------------------------

    def build_tokenizer(self, text: str):
        chars = sorted(set(text))
        self.itos = chars
        self.stoi = {c: i for i, c in enumerate(chars)}

    def encode(self, text: str):
        if self.stoi is None:
            raise RuntimeError("tokenizer 未初始化：先调用 build_tokenizer()")
        unk = 0
        return [self.stoi.get(c, unk) for c in text]

    def decode(self, ids) -> str:
        if self.itos is None:
            raise RuntimeError("tokenizer 未初始化")
        return "".join(self.itos[i] for i in ids)
