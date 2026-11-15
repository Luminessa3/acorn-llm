"""
acorn.gpu_model — int4 权重常驻显存 + 自研 CUDA 内核的 LLaMA 推理
================================================================
与 TorchLlamaModel（fp32 物化）的区别:
  - 权重以 int4 压缩态常驻显存 (0.5 B/参数) -> 8B 模型显存占用 ÷8
  - 线性层走自研 NVRTC 内核（在线解包，不物化 fp 矩阵）
  - 其余算子（RMSNorm/RoPE/GQA/SwiGLU/softmax）用 torch 在 GPU 上做

适合: 小模型(0.5B~1.5B)全量入显存 -> 用 GPU 的带宽优势
      大模型(8B+)显存不足时仍需层分割(M3)
"""
from __future__ import annotations

import math

from . import _ops as ops
from .pack import Int4Tensor

if ops.HAS_NUMPY:
    import numpy as _np

try:
    import torch as _torch
except Exception:
    _torch = None


class TorchInt4LlamaModel:
    """int4 权重 + CUDA 内核的 LLaMA 推理模型。"""

    def __init__(self, config, params: dict, device: str = None, verbose=True):
        import torch
        from . import gpu_int4 as GI
        if not GI.available():
            raise RuntimeError(f"GPU int4 内核不可用: {GI.info().get('err')}")
        self.cfg = config
        self.config = config
        self.kv_cache_kind = "fp32"
        self.ctx_override = None
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available()
                                          else "cpu"))
        self.torch = torch
        self._tensors = params
        # 1) int4 权重 -> GPU uint8 张量（压缩态常驻）
        self.I4 = {}          # name -> (packed_uint8, scales, out_dim, group)
        self.FP = {}          # name -> torch tensor (fp32 小张量: norm/bias)
        n_bytes = 0
        for name, w in params.items():
            if isinstance(w, Int4Tensor):
                pb = torch.frombuffer(bytearray(w.packed), dtype=torch.uint8).to(self.dev)
                sc = torch.as_tensor(w.scales, dtype=torch.float32, device=self.dev)
                # (packed, scales, out_dim, group): out_dim 不能从 scales 长度推
                # (分组量化时 scales 长度 = out_dim * 组数)
                self.I4[name] = (pb, sc, int(w.out_dim), int(getattr(w, "group", 0) or 0))
                n_bytes += w.nbytes()
            else:
                arr = w if isinstance(w, _np.ndarray) else _np.asarray(w)
                self.FP[name] = torch.as_tensor(arr, dtype=torch.float32, device=self.dev)
                n_bytes += arr.nbytes
        if verbose:
            print(f"  [gpu-int4] {len(self.I4)} 个 int4 张量常驻显存 "
                  f"({n_bytes/1e6:.0f} MB, {n_bytes/max(sum(v.numel() for v in self.FP.values()),1):.2f} B/参数级)")
        self._rope_cache = {}
        self._resident_bytes = n_bytes

    # ------------------------------------------------------------------

    def resident_bytes(self):
        """int4 权重常驻显存字节数（不含 KV Cache 与临时缓冲）。"""
        return int(self._resident_bytes)

    def num_params(self):
        n = 0
        for pb, sc in self.I4.values():
            n += int(sc.shape[0])
        for t in self.FP.values():
            n += int(t.numel())
        return n

    def _rope(self, x, positions, n_heads):
        """x: (T, n_heads*hd) -> 旋转位置编码 (rotate_half 语义)。"""
        torch = self.torch
        cfg = self.cfg
        hd = cfg.head_dim
        T, _ = x.shape
        arr = x.view(T, n_heads, hd)
        inv = cfg.rope_theta ** (
            -torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd)
        ang = torch.as_tensor(positions, dtype=torch.float32,
                              device=x.device)[:, None] * inv[None, :]
        cos = torch.cos(ang)[:, None, :]
        sin = torch.sin(ang)[:, None, :]
        x1, x2 = arr[..., :hd // 2], arr[..., hd // 2:]
        out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        return out.reshape(T, n_heads * hd)

    def _rms(self, x, w, eps):
        torch = self.torch
        ms = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(ms + eps) * w

    def _deq_i4(self, name):
        """分组 int4 张量 -> fp32 torch 张量(缓存)。"""
        torch = self.torch
        cache = getattr(self, "_DEQ", None)
        if cache is None:
            cache = {}
            self._DEQ = cache
        if name in cache:
            return cache[name]
        from .pack import dequantize_int4_blocks
        t = self._tensors[name]
        w = dequantize_int4_blocks(t.packed, t.scales, (t.in_dim, t.out_dim),
                                   group=getattr(t, "group", 0) or 0)
        w = torch.as_tensor(_np.asarray(w, dtype="float32"), device=self.dev)
        cache[name] = w
        return w

    def _lin(self, x, name, bias_name=None):
        """x: (T, in) -> (T, out)。int4 权重走 CUDA 内核。"""
        torch = self.torch
        from . import gpu_int4 as GI
        if name in self.I4:
            pb, sc, out_dim, group = self.I4[name]
            T, in_dim = x.shape
            if group:
                # 分组量化(g=128): CUDA int4 内核暂不支持每组 scale
                # -> 解量化后走标准 matmul(正确优先; GPU 路径本就慢于 CPU int4)
                w = self._deq_i4(name)
                y = x @ w
                b = self.FP.get(bias_name) if bias_name else None
                if b is None and name.endswith("_proj.weight"):
                    b = self.FP.get(name.replace("_proj.weight", "_proj.bias"))
                if b is not None:
                    y = y + b
                return y
            row_bytes = (in_dim + 1) // 2
            y = torch.zeros((T, out_dim), dtype=torch.float32, device=x.device)
            xf = x.reshape(-1).contiguous()
            if T == 1:
                GI.int4_gemv(pb, sc, xf, y.reshape(-1), out_dim, in_dim, row_bytes)
            else:
                GI.int4_gemm(pb, sc, xf, y.reshape(-1), out_dim, in_dim, row_bytes,
                             rows=T)
            b = self.FP.get(bias_name) if bias_name else None
            if b is None and name.endswith("_proj.weight"):
                cand = name.replace("_proj.weight", "_proj.bias")
                b = self.FP.get(cand)
            if b is not None:
                y = y + b
            return y
        w = self.FP[name]
        y = x @ w
        b = self.FP.get(bias_name) if bias_name else None
        if b is None and name.endswith("_proj.weight"):
            b = self.FP.get(name.replace("_proj.weight", "_proj.bias"))
        if b is not None:
            y = y + b
        return y

    # ------------------------------------------------------------------

    def _forward_all(self, ids, cache=None):
        torch = self.torch
        cfg = self.cfg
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

        emb = self.FP.get("model.embed_tokens.weight")
        if emb is None:
            # 嵌入表也是 int4 -> 用自研 gather 内核（保持 0.5B/参数）
            from . import gpu_int4 as GI
            pb, sc, emb_out, emb_group = self.I4["model.embed_tokens.weight"]
            d = cfg.hidden_size
            if emb_group:
                # 分组量化: CUDA gather 内核不支持每组 scale -> 解量化后按行取
                w = self._deq_i4("model.embed_tokens.weight")   # (d, V)
                x = w[:, torch.as_tensor(list(ids), device=dev)].T.contiguous()
            else:
                V = sc.shape[0]
                idx_t = torch.as_tensor(list(ids), dtype=torch.int32, device=dev)
                x = torch.zeros((n, d), dtype=torch.float32, device=dev)
                GI.int4_gather(pb, sc, idx_t, x.reshape(-1), d, V, (d + 1) // 2)
        else:
            x = emb[torch.as_tensor(ids, device=dev)]

        for li in range(cfg.num_hidden_layers):
            pre = f"model.layers.{li}."
            h = self._rms(x, self.FP[pre + "input_layernorm.weight"], eps)
            if pre + "self_attn.qkv_proj.weight" in self.I4:
                qkv = self._lin(h, pre + "self_attn.qkv_proj.weight",
                                pre + "self_attn.qkv_proj.bias")
                dq, dk = H * hd, KVH * hd
                q, k, v = qkv[:, :dq], qkv[:, dq:dq + dk], qkv[:, dq + dk:]
            else:
                q = self._lin(h, pre + "self_attn.q_proj.weight")
                k = self._lin(h, pre + "self_attn.k_proj.weight")
                v = self._lin(h, pre + "self_attn.v_proj.weight")
            if cfg.qk_norm:
                qn = self.FP.get(pre + "self_attn.q_norm.weight")
                kn = self.FP.get(pre + "self_attn.k_norm.weight")
                if qn is not None:
                    q = self._rms(q.view(n, H, hd), qn, eps).view(n, -1)
                if kn is not None:
                    k = self._rms(k.view(n, KVH, hd), kn, eps).view(n, -1)
            q = self._rope(q, positions, H)
            k = self._rope(k, positions, KVH)

            kc = cache["k"].get(li)
            if kc is None:
                kc = torch.zeros((cfg.max_position_embeddings, KVH * hd),
                                 dtype=torch.float32, device=dev)
                cache["k"][li] = kc
            vc = cache["v"].get(li)
            if vc is None:
                vc = torch.zeros_like(kc)
                cache["v"][li] = vc
            kc[pos0:pos0 + n] = k
            vc[pos0:pos0 + n] = v
            mlen = pos0 + n

            kidx = torch.arange(H, device=dev) // n_rep
            kk = kc[:mlen].view(mlen, KVH, hd)[:, kidx, :]     # (m, H, hd)
            vv = vc[:mlen].view(mlen, KVH, hd)[:, kidx, :]     # (m, H, hd)
            qq = q.view(n, H, hd)                              # (n, H, hd)
            scores = torch.einsum("nhd,mhd->nhm", qq, kk) / math.sqrt(hd)
            qpos = torch.as_tensor(positions, device=dev)[:, None]
            kpos = torch.arange(mlen, device=dev)[None, :]
            scores = scores.masked_fill((kpos > qpos)[:, None, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)               # (n, H, m)
            ctxm = torch.einsum("nhm,mhd->nhd", probs, vv).reshape(n, -1)
            x = x + self._lin(ctxm, pre + "self_attn.o_proj.weight")

            h2 = self._rms(x, self.FP[pre + "post_attention_layernorm.weight"], eps)
            if pre + "mlp.gate_up_proj.weight" in self.I4:
                gu = self._lin(h2, pre + "mlp.gate_up_proj.weight")
                gate, up = gu[:, :cfg.intermediate_size], gu[:, cfg.intermediate_size:]
            else:
                gate = self._lin(h2, pre + "mlp.gate_proj.weight")
                up = self._lin(h2, pre + "mlp.up_proj.weight")
            act = torch.nn.functional.silu(gate) * up
            x = x + self._lin(act, pre + "mlp.down_proj.weight")

        cache["len"] = pos0 + n
        x = self._rms(x, self.FP["model.norm.weight"], eps)
        head = self.FP.get("lm_head.weight")
        if head is None:
            # tied: 嵌入表 int4 -> 用内核做最后一层 GEMV
            # 注意: GEMV 只处理单行, 必须取【最后一行】(prefill 时 x 是 (T,d))
            emb_name = "model.embed_tokens.weight"
            pb, sc, emb_out, emb_group = self.I4[emb_name]
            in_dim = cfg.hidden_size
            if emb_group:
                # 分组量化: CUDA 内核不支持每组 scale -> 解量化后走 BLAS
                w = self._deq_i4(emb_name)              # (in_dim, V)
                return (x[-1:] @ w), cache
            out_dim = sc.shape[0]
            y = torch.zeros((1, out_dim), dtype=torch.float32, device=dev)
            from . import gpu_int4 as GI
            GI.int4_gemv(pb, sc, x[-1:].reshape(-1).contiguous(), y.reshape(-1),
                         out_dim, in_dim, (in_dim + 1) // 2)
            return y, cache
        return x @ head.T, cache

    # ---- LlamaModel 兼容接口 ----

    def forward(self, ids, cache=None):
        logits_all, cache = self._forward_all(ids, cache)
        return logits_all[-1].float().cpu().numpy(), cache

    def forward_single(self, last_id, cache):
        return self.forward([last_id], cache)

    def forward_batch(self, ids, cache):
        logits_all, cache = self._forward_all(ids, cache)
        return logits_all.float().cpu().numpy()
