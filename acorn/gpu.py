"""
acorn.gpu — CUDA 后端（torch）
================================
发现: 本机有 NVIDIA Quadro P620 (4GB, Pascal) —— 装了 cu126 torch 后可用。
Pascal 的 FP16 吞吐受限, 故权重用 **fp32** 放显存:
  0.5B fp32 ≈ 2.0GB ✓ 装得下
  8B  fp32 ≈ 33GB  ✗（需层分割, 见 TODO）

decode 是显存带宽受限: P620 ~96 GB/s vs CPU 26 GB/s -> 理论 ~3.7x。
接口与 LlamaModel 对齐: forward / forward_single / forward_batch。
"""
from __future__ import annotations

import math

from . import _ops as ops
from .pack import Int4Tensor

if ops.HAS_NUMPY:
    import numpy as _np

try:
    import torch as _torch
    HAS_TORCH = True
except Exception:
    _torch = None
    HAS_TORCH = False


def cuda_available() -> bool:
    return HAS_TORCH and _torch.cuda.is_available()


def gpu_name() -> str:
    return _torch.cuda.get_device_name(0) if cuda_available() else "none"


class TorchLlamaModel:
    """LLaMA 前向的 torch/CUDA 实现（与 LlamaModel 同接口子集）。

    权重在构造时一次性搬上 GPU（fp32）; KV cache 也在 GPU。
    """

    def __init__(self, config, params: dict, device: str = None,
                 dtype=None, verbose=True):
        import torch
        self.cfg = config
        self.config = config          # LlamaModel 接口兼容
        self.kv_cache_kind = "fp32"   # GPU 上 KV 即为 fp32
        self.ctx_override = None
        self.dev = torch.device(device or ("cuda" if cuda_available() else "cpu"))
        # Pascal 的 fp16 慢 —— 默认 fp32
        self.dtype = dtype or torch.float32
        t0 = __import__("time").time()
        P = {}
        for name, w in params.items():
            if isinstance(w, Int4Tensor):
                arr = w.dequantize()                    # numpy (in,out)
            elif ops.HAS_NUMPY and isinstance(w, _np.ndarray):
                arr = w.T if w.ndim == 2 else w         # HF (out,in)->(in,out)
            else:
                arr = _np.asarray(w)
                if arr.ndim == 2:
                    arr = arr.T
            t = torch.from_numpy(_np.ascontiguousarray(arr)).to(self.dtype)
            P[name] = t.to(self.dev)
        self.P = P
        if verbose:
            n = sum(t.numel() for t in P.values())
            print(f"  [gpu] {n/1e9:.2f}B 参数 -> {self.dev} "
                  f"({self.dtype}), 装载 {__import__('time').time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # 基元
    # ------------------------------------------------------------------

    def _rms(self, x, w, eps):
        return x * _torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def _rope(self, x, positions, n_heads):
        cfg = self.cfg
        hd = cfg.head_dim
        arr = x.view(-1, n_heads, hd)
        inv = cfg.rope_theta ** (
            -_torch.arange(0, hd, 2, dtype=x.dtype, device=x.device) / hd)
        ang = _torch.tensor(positions, dtype=x.dtype, device=x.device)[:, None] * inv[None]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        x1, x2 = arr[..., :hd // 2], arr[..., hd // 2:]
        return _torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin],
                          dim=-1).view(-1, n_heads * hd)

    def _lin(self, x, name, bias_name=None):
        """x @ W（W 已是 (in,out)）+ 可选 bias。"""
        y = x @ self.P[name]
        b = self.P.get(bias_name) if bias_name else None
        if b is None:
            b = self.P.get(name.replace("_proj.weight", "_proj.bias"))
        if b is not None:
            y = y + b
        return y

    # ------------------------------------------------------------------
    # 前向（多 token, 返回每行 logits 的 torch 张量）
    # ------------------------------------------------------------------

    def _forward_all(self, ids, cache=None):
        import torch
        cfg = self.cfg
        P = self.P
        hd = cfg.head_dim
        H, KVH = cfg.num_attention_heads, cfg.num_key_value_heads
        n_rep = H // KVH
        eps = cfg.rms_norm_eps
        n = len(ids)
        dev = self.dev

        if cache is None:
            cache = {"len": 0, "k": {}, "v": {}}
            pos0 = 0
        else:
            pos0 = cache["len"]
        positions = list(range(pos0, pos0 + n))

        x = P["model.embed_tokens.weight"].T[          # (d,V).T -> (V,d) 行查表
            _torch.tensor(ids, device=dev)]

        for li in range(cfg.num_hidden_layers):
            pre = f"model.layers.{li}."
            h = self._rms(x, P[pre + "input_layernorm.weight"], eps)
            if pre + "self_attn.qkv_proj.weight" in P:
                qkv = self._lin(h, pre + "self_attn.qkv_proj.weight",
                                pre + "self_attn.qkv_proj.bias")
                dq = H * hd
                dk = KVH * hd
                q, k, v = qkv[:, :dq], qkv[:, dq:dq + dk], qkv[:, dq + dk:]
            else:
                q = self._lin(h, pre + "self_attn.q_proj.weight")
                k = self._lin(h, pre + "self_attn.k_proj.weight")
                v = self._lin(h, pre + "self_attn.v_proj.weight")
            if cfg.qk_norm:
                qn = P.get(pre + "self_attn.q_norm.weight")
                kn = P.get(pre + "self_attn.k_norm.weight")
                if qn is not None:
                    q = self._rms(q.view(n, H, hd), qn, eps).view(n, -1)
                if kn is not None:
                    k = self._rms(k.view(n, KVH, hd), kn, eps).view(n, -1)
            q = self._rope(q, positions, H)
            k = self._rope(k, positions, KVH)

            kc = cache["k"].get(li)
            if kc is None:
                ctx = self.ctx_max
                kc = _torch.zeros(ctx, KVH * hd, dtype=x.dtype, device=dev)
                cache["k"][li] = kc
            vc = cache["v"].get(li)
            if vc is None:
                vc = _torch.zeros_like(kc)
                cache["v"][li] = vc
            m = pos0 + n
            kc[pos0:m] = k
            vc[pos0:m] = v

            kidx = _torch.arange(H, device=dev) // n_rep
            kk = kc[:m].view(m, KVH, hd)[:, kidx, :]      # (m, H, hd)
            vv = vc[:m].view(m, KVH, hd)[:, kidx, :]
            qq = q.view(n, H, hd)
            scores = _torch.einsum("thd,mhd->thm", qq, kk) / math.sqrt(hd)
            qpos = _torch.tensor(positions, device=dev)[:, None]
            kpos = _torch.arange(m, device=dev)[None, :]
            scores = scores.masked_fill((kpos > qpos)[:, None, :], float("-inf"))
            probs = scores.softmax(-1)
            ctxm = _torch.einsum("thm,mhd->thd", probs, vv).reshape(n, -1)
            x = x + self._lin(ctxm, pre + "self_attn.o_proj.weight")

            h2 = self._rms(x, P[pre + "post_attention_layernorm.weight"], eps)
            if pre + "mlp.gate_up_proj.weight" in P:
                gu = self._lin(h2, pre + "mlp.gate_up_proj.weight")
                gate, up = gu[:, :cfg.intermediate_size], gu[:, cfg.intermediate_size:]
            else:
                gate = self._lin(h2, pre + "mlp.gate_proj.weight")
                up = self._lin(h2, pre + "mlp.up_proj.weight")
            x = x + self._lin(_torch.nn.functional.silu(gate) * up,
                              pre + "mlp.down_proj.weight")

        cache["len"] = pos0 + n
        x = self._rms(x, P["model.norm.weight"], eps)
        head = P.get("lm_head.weight")
        if head is None:
            head = P["model.embed_tokens.weight"]      # tied: (d,V)
        return x @ head, cache                    # (n,V); 权重已 (in,out) 无需转置

    @property
    def ctx_max(self):
        return getattr(self.cfg, "_ctx_override", None) or \
            self.cfg.max_position_embeddings

    # ---- LlamaModel 兼容接口 ----

    def forward(self, ids, cache=None):
        logits_all, cache = self._forward_all(ids, cache)
        return logits_all[-1].float().cpu().numpy(), cache

    def forward_single(self, last_id, cache):
        return self.forward([last_id], cache)

    def forward_batch(self, ids, cache):
        """投机解码用: 返回 (K, V) numpy。"""
        logits_all, cache = self._forward_all(ids, cache)
        return logits_all.float().cpu().numpy()

    # ------------------------------------------------------------------
    # CUDA Graph 解码内核（自研 GPU 路径）
    # ------------------------------------------------------------------

    def build_decode_graph(self, ctx: int = None, warmup: int = 3):
        """捕获"单 token 解码步"为 CUDA Graph —— 之后每 token 只回放一次，
        消除 eager 的 ~250 次内核发射（这是 GPU 慢的真正原因）。

        注意力改为对整个预分配 cache 的全长度计算 + 位置掩码
        （graph 静态形状的标准做法；2048 长度在 GPU 上开销可忽略）。
        """
        import torch
        assert self.dev.type == "cuda"
        cfg = self.cfg
        P = self.P
        hd = cfg.head_dim
        H, KVH = cfg.num_attention_heads, cfg.num_key_value_heads
        n_rep = H // KVH
        eps = cfg.rms_norm_eps
        ctx = ctx or self.ctx_max

        # 静态缓冲（图内原地更新）
        self.g_id = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.g_pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.g_kpos = torch.arange(ctx, device=self.dev)
        self.g_kv = {}                     # (layer) -> (kc, vc) 预分配
        for li in range(cfg.num_hidden_layers):
            kc = torch.zeros(ctx, KVH * hd, dtype=self.dtype, device=self.dev)
            vc = torch.zeros_like(kc)
            self.g_kv[li] = (kc, vc)
        kidx = torch.arange(H, device=self.dev) // n_rep

        inv = cfg.rope_theta ** (
            -torch.arange(0, hd, 2, dtype=self.dtype, device=self.dev) / hd)

        def decode_step():
            x = P["model.embed_tokens.weight"].T[self.g_id]
            pos_f = self.g_pos.to(self.dtype)
            for li in range(cfg.num_hidden_layers):
                pre = f"model.layers.{li}."
                h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * \
                    P[pre + "input_layernorm.weight"]
                if pre + "self_attn.qkv_proj.weight" in P:
                    qkv = h @ P[pre + "self_attn.qkv_proj.weight"]
                    b = P.get(pre + "self_attn.qkv_proj.bias")
                    if b is not None:
                        qkv = qkv + b
                    dq = H * hd; dk = KVH * hd
                    q, k, v = qkv[:, :dq], qkv[:, dq:dq + dk], qkv[:, dq + dk:]
                else:
                    q = h @ P[pre + "self_attn.q_proj.weight"]
                    k = h @ P[pre + "self_attn.k_proj.weight"]
                    v = h @ P[pre + "self_attn.v_proj.weight"]
                    bq = P.get(pre + "self_attn.q_proj.bias")
                    if bq is not None: q = q + bq
                    bk = P.get(pre + "self_attn.k_proj.bias")
                    if bk is not None: k = k + bk
                    bv = P.get(pre + "self_attn.v_proj.bias")
                    if bv is not None: v = v + bv
                if cfg.qk_norm:
                    qn = P.get(pre + "self_attn.q_norm.weight")
                    kn = P.get(pre + "self_attn.k_norm.weight")
                    if qn is not None:
                        q = (q.view(1, H, hd) * torch.rsqrt(
                            q.view(1, H, hd).pow(2).mean(-1, keepdim=True) + eps)
                            * qn).view(1, -1)
                    if kn is not None:
                        k = (k.view(1, KVH, hd) * torch.rsqrt(
                            k.view(1, KVH, hd).pow(2).mean(-1, keepdim=True) + eps)
                            * kn).view(1, -1)
                ang = pos_f[:, None] * inv[None]
                cos, sin = ang.cos(), ang.sin()
                cosB = torch.cat([cos, cos], -1); sinB = torch.cat([sin, sin], -1)

                def rot(t, nh):
                    a = t.view(1, nh, hd)
                    x1, x2 = a[..., :hd // 2], a[..., hd // 2:]
                    return torch.cat([x1 * cos - x2 * sin,
                                      x2 * cos + x1 * sin], -1).view(1, nh * hd)
                q = rot(q, H); k = rot(k, KVH)

                kc, vc = self.g_kv[li]
                kc.index_copy_(0, self.g_pos, k)
                vc.index_copy_(0, self.g_pos, v)
                kk = kc.view(ctx, KVH, hd)[:, kidx, :].permute(1, 0, 2)  # (H,ctx,hd)
                vv = vc.view(ctx, KVH, hd)[:, kidx, :].permute(1, 0, 2)
                sc = (q.view(1, H, 1, hd) * kk.unsqueeze(0)).sum(-1) / math.sqrt(hd)
                sc = sc.masked_fill(self.g_kpos.view(1, 1, ctx) > self.g_pos.view(1, 1),
                                    float("-inf"))
                sc = sc.softmax(-1)
                ctxm = (sc.unsqueeze(-1) * vv.unsqueeze(0)).sum(2).view(1, -1)
                x = x + ctxm @ P[pre + "self_attn.o_proj.weight"]
                h2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * \
                    P[pre + "post_attention_layernorm.weight"]
                if pre + "mlp.gate_up_proj.weight" in P:
                    gu = h2 @ P[pre + "mlp.gate_up_proj.weight"]
                    gate, up = gu[:, :cfg.intermediate_size], \
                        gu[:, cfg.intermediate_size:]
                else:
                    gate = h2 @ P[pre + "mlp.gate_proj.weight"]
                    up = h2 @ P[pre + "mlp.up_proj.weight"]
                x = x + (torch.nn.functional.silu(gate) * up) @ \
                    P[pre + "mlp.down_proj.weight"]
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * \
                P["model.norm.weight"]
            head = P.get("lm_head.weight")
            if head is None:
                head = P["model.embed_tokens.weight"]
            return x @ head                              # (1, V)

        # 预热（side stream, 分配稳定后捕获）
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                out = decode_step()
        torch.cuda.current_stream().wait_stream(s)
        self.g_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_graph):
            self.g_logits = decode_step()
        self.g_ready = True
        self._g_ctx = ctx
        return self

    def graph_decode(self, token_id: int, pos: int):
        """回放解码步: 返回 logits (V,) numpy, 并推进 g_pos 语义位置。"""
        import torch
        assert getattr(self, "g_ready", False), "先 build_decode_graph()"
        v = self.P["model.embed_tokens.weight"].shape[1] - 1
        self.g_id.fill_(max(0, min(int(token_id), v)))
        self.g_pos.fill_(max(0, min(int(pos), self._g_ctx - 1)))
        self.g_graph.replay()
        return self.g_logits[0].float().cpu().numpy()
