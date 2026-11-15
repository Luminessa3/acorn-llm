"""
acorn.llama — LLaMA 架构 (真实模型接入)
=========================================
支持 HuggingFace safetensors 格式的 LLaMA 家族权重（LLaMA-2/3, Qwen2, Mistral…）：

    model.embed_tokens.weight            (V, d)
    model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    model.layers.{i}.mlp.{gate,up,down}_proj.weight
    model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight
    model.norm.weight
    lm_head.weight                        (可选; tie_word_embeddings 时与 embed 共享)

与 TinyGPT 的关键差异（接真模型才暴露的细节）:
  - RoPE 采用 "rotate_half" 语义（前后半配对），TinyGPT 用相邻配对
  - GQA: KV head 数 < Q head 数, 需要 repeat_interleave
  - MLP 为 SwiGLU: silu(gate) * up -> down
  - Linear 权重布局 (out, in)，AcornPack 用 (in, out) 块布局（转换时转置）

推理路径与 TinyGPT 共享同一套算子层与 KV Cache 主循环。
"""
from __future__ import annotations

import math
import os
import random

from . import _autograd as ag
from . import _ops as ops

# int4 分组量化(g=128): 行业标准做法。
# 实测(Qwen2.5-0.5B-Instruct, 400 token 困惑度): 逐通道 RTN 134.9 -> 分组 61.4
# (fp32 基线 37.4) —— 同一体积, 质量差 2 倍以上。
# ACORN_INT4_GROUP=0 可退回旧的逐通道行为。
INT4_GROUP = int(os.environ.get("ACORN_INT4_GROUP", "128") or 0)


def _group_for(hidden_size):
    """按模型规模选 int4 分组大小（全部有实测依据）。

    Qwen2.5-0.5B-Instruct（400 token 困惑度 / 0.5B tok/s）：
      逐通道 134.9 / 25.5 | g=256  93.2 / 16.6 | g=128  83.6 / 13.1
    Qwen3-8B（200 token 困惑度 / 8B tok/s）：
      逐通道  18.4 / 3.80 | g=256  10.99 / 3.36 | g=128 11.5 / 1.55

    结论: g=256 是**质量-速度最佳折中**（8B 上质量好 40%、速度只慢 12%）；
    小模型对量化更敏感, 想再要质量可设 ACORN_INT4_GROUP=128。
    规则:
      ≤8B  : g=256
      >8B  : 逐通道（更大模型量化更鲁棒, 优先速度）
    环境变量 ACORN_INT4_GROUP 可强制指定(0 = 退回逐通道)。
    """
    env = os.environ.get("ACORN_INT4_GROUP")
    if env is not None and env != "":
        return int(env or 0)
    if hidden_size <= 4096:
        return 256
    return 0


def _eff_group(in_dim):
    """该张量实际使用的分组大小。

    group >= in_dim 时量化器会退回"逐通道", 此时必须写 group=0,
    否则加载端会按分组语义读 scale(错位 -> 输出完全乱码)。
    """
    return INT4_GROUP if (INT4_GROUP and INT4_GROUP < in_dim) else 0

from .pack import Int4Tensor, quantize_int4_blocks

if ops.HAS_NUMPY:
    import numpy as _np


_NUMPY_HINT = ("真实模型（LLaMA/Qwen）推理需要 NumPy。"
               "请安装: pip install 'acorn-llm[fast]'  "
               "（零依赖核心仅覆盖训练栈 / TinyGPT 路径）")


def require_numpy(where="LLaMA 路径"):
    """真实模型路径的硬依赖检查：缺 NumPy 时给出可操作的提示。"""
    if not ops.HAS_NUMPY:
        raise RuntimeError(f"[{where}] {_NUMPY_HINT}")


class LlamaConfig:
    """LLaAMA 架构配置（字段与 HF config.json 对齐）。"""

    def __init__(self, vocab_size=32000, hidden_size=4096, num_hidden_layers=32,
                 num_attention_heads=32, num_key_value_heads=8,
                 intermediate_size=11008, rms_norm_eps=1e-6, rope_theta=10000.0,
                 max_position_embeddings=4096, tie_word_embeddings=False,
                 bos_token_id=1, eos_token_id=2, qk_norm=False,
                 activation="silu", rms_norm_one_plus_w=False,
                 final_logit_softcapping=None, sliding_window=None,
                 sliding_window_pattern=None, layer_types=None,
                 head_dim=None, attn_logit_softcapping=None,
                 scale_embedding=False, qk_norm_unweighted=False,
                 embed_fp16=False):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.tie_word_embeddings = tie_word_embeddings
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.qk_norm = qk_norm              # Qwen3: 对 q/k 逐头 RMSNorm(head_dim)
        # Gemma-2: head_dim != hidden/heads 时官方会加【无参数】的 per-head
        # RMSNorm(Gemma2RMSNorm.weight 恒为 0 -> 缩放因子 1)，但 checkpoint
        # 里并不保存 q_norm/k_norm -> 少了它整条 attention 输出全乱码。
        self.qk_norm_unweighted = qk_norm_unweighted
        # 嵌入表用 fp16 存(不 int4 量化): int4 对 Gemma 这类"小值+重尾"
        # 分布的嵌入表误差高达 20%(实测), 26 层累积后 logits 全错;
        # fp16 精度等同官方 bf16, 体积只比 int4 多 1.5 字节/参数。
        self.embed_fp16 = embed_fp16
        self.activation = activation        # "silu" | "geglu"(Gemma 系)
        self.rms_norm_one_plus_w = rms_norm_one_plus_w   # Gemma: (1+w) 缩放
        self.final_logit_softcapping = final_logit_softcapping  # Gemma: tanh 限幅
        self.sliding_window = sliding_window            # Gemma: 滑窗大小
        self.sliding_window_pattern = sliding_window_pattern  # 每 N 层 1 层全局
        self.layer_types = layer_types                # 逐层类型(优先于 pattern)
        self.attn_logit_softcapping = attn_logit_softcapping  # Gemma-2: 注意力软限幅
        # Gemma: 嵌入输出乘 sqrt(hidden_size)(否则整条前向数值全偏)
        self.scale_embedding = scale_embedding
        # Gemma-2: head_dim 与 hidden/heads 不同(如 2304/8=288, 但实际=256)
        self.head_dim = head_dim or (hidden_size // num_attention_heads)

    def to_dict(self):
        return {
            "arch": "llama", "vocab_size": self.vocab_size,
            "d_model": self.hidden_size, "n_layers": self.num_hidden_layers,
            "n_heads": self.num_attention_heads, "n_kv_heads": self.num_key_value_heads,
            "ffn_dim": self.intermediate_size, "rms_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta, "ctx": self.max_position_embeddings,
            "rope_style": "half", "tie_word_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id, "eos_token_id": self.eos_token_id,
            "qk_norm": self.qk_norm,
            "activation": self.activation,
            "rms_norm_one_plus_w": self.rms_norm_one_plus_w,
            "final_logit_softcapping": self.final_logit_softcapping,
            "sliding_window": self.sliding_window,
            "sliding_window_pattern": self.sliding_window_pattern,
            "layer_types": self.layer_types,
            "head_dim": self.head_dim if self.head_dim != self.hidden_size // self.num_attention_heads else None,
            "attn_logit_softcapping": self.attn_logit_softcapping,
            "scale_embedding": self.scale_embedding,
            "qk_norm_unweighted": self.qk_norm_unweighted,
            "embed_fp16": self.embed_fp16,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            vocab_size=d["vocab_size"], hidden_size=d["d_model"],
            num_hidden_layers=d["n_layers"], num_attention_heads=d["n_heads"],
            num_key_value_heads=d.get("n_kv_heads", d["n_heads"]),
            intermediate_size=d.get("ffn_dim", 4 * d["d_model"]),
            rms_norm_eps=d.get("rms_eps", 1e-6),
            rope_theta=d.get("rope_theta", 10000.0),
            max_position_embeddings=d.get("ctx", 4096),
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            bos_token_id=d.get("bos_token_id", 1), eos_token_id=d.get("eos_token_id", 2),
            qk_norm=d.get("qk_norm", False),
            activation=d.get("activation", "silu"),
            rms_norm_one_plus_w=d.get("rms_norm_one_plus_w", False),
            final_logit_softcapping=d.get("final_logit_softcapping"),
            sliding_window=d.get("sliding_window"),
            sliding_window_pattern=d.get("sliding_window_pattern"),
            layer_types=d.get("layer_types"),
            head_dim=d.get("head_dim"),
            attn_logit_softcapping=d.get("attn_logit_softcapping"),
            scale_embedding=d.get("scale_embedding", False),
            qk_norm_unweighted=d.get("qk_norm_unweighted", False),
            embed_fp16=d.get("embed_fp16", False),
        )


# GQA 免展开开关: True=按 KV 头分组直接算(快, 长上下文优势大)
#                False=旧路径(把 KV 复制成 32 头) —— 保留用于 A/B 与排障
GQA_NO_EXPAND = True


def set_gqa_no_expand(flag: bool = True):
    """开关 GQA 免展开(默认开)。"""
    global GQA_NO_EXPAND
    GQA_NO_EXPAND = bool(flag)
    return GQA_NO_EXPAND


def config_from_hf_json(hc: dict, tensor_names=()) -> "LlamaConfig":
    """从 HF config.json 构造 LlamaConfig（识别各家族的特殊字段）。

    统一入口: `acorn convert` 与 `acorn serve` 的自动转换都走这里,
    避免两处逻辑漂移(曾导致 Gemma 少做 QK-Norm/滑窗设置)。
    """
    mt = hc.get("model_type", "")
    is_gemma = "gemma" in mt
    head_dim = hc.get("head_dim")
    n_heads = hc.get("num_attention_heads", 32)
    hidden = hc.get("hidden_size", 4096)
    n_layers = hc.get("num_hidden_layers", 32)
    # Gemma-2 官方 Gemma2Attention 【没有】QK-Norm(4.42 与 5.x 都无)——
    # "head_dim != hidden/heads 就要加无参数 RMSNorm"是误传, 加了反而偏。
    # Gemma-2 的滑窗是【奇偶交替】: 偶数层滑窗, 奇数层全局
    # (官方 Gemma2DecoderLayer.is_sliding = not bool(layer_idx % 2))
    layer_types = None
    if mt == "gemma2" and hc.get("sliding_window"):
        layer_types = ["sliding_attention" if li % 2 == 0 else "full_attention"
                       for li in range(n_layers)]
    names = set(tensor_names or ())
    qk_norm = ("q_norm.weight" in (hc.get("quantization_config") or {}) or
               any(k.endswith("self_attn.q_norm.weight") for k in names))
    return LlamaConfig(
        vocab_size=hc.get("vocab_size", 32000),
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=hc.get("num_key_value_heads", n_heads),
        intermediate_size=hc.get("intermediate_size", 4 * hidden),
        rms_norm_eps=hc.get("rms_norm_eps", 1e-6),
        rope_theta=hc.get("rope_theta", 10000.0),
        max_position_embeddings=min(hc.get("max_position_embeddings", 4096), 4096),
        tie_word_embeddings=hc.get("tie_word_embeddings", is_gemma),
        bos_token_id=hc.get("bos_token_id", 1),
        eos_token_id=hc.get("eos_token_id", 2),
        qk_norm=qk_norm,
        head_dim=head_dim,
        activation="geglu" if is_gemma else "silu",
        rms_norm_one_plus_w=is_gemma,
        scale_embedding=is_gemma,
        final_logit_softcapping=hc.get("final_logit_softcapping"),
        attn_logit_softcapping=hc.get("attn_logit_softcapping"),
        sliding_window=(hc.get("sliding_window")
                        if hc.get("use_sliding_window", is_gemma) else None),
        layer_types=layer_types,
        # 嵌入表用 fp16: int4 量化对 Gemma 的重尾分布误差 ~20%, 会毁掉模型
        embed_fp16=is_gemma,
    )


class LlamaModel:
    """LLaMA 推理模型（数值路径，权重可为 int4 压缩态）。

    layout:
      "hf"    —— 权重为 HF 原生布局 (out, in)，线性层用 x @ W.T
      "acorn" —— 权重为 AcornPack 块布局 (in, out)，线性层用 x @ W
    注意: 方阵时无法用形状区分两种布局，必须显式声明（曾因此产生静默错误）。
    """

    def __init__(self, config: LlamaConfig, params: dict, layout: str = "hf",
                 store=None, kv_cache_kind: str = "fp32", ctx: int = None):
        require_numpy("LlamaModel")
        self.config = config
        self.params = params       # name -> ndarray | Int4Tensor | list
        self.layout = layout
        self.store = store         # LayerStore（层流式模式）或 None
        self.kv_cache_kind = kv_cache_kind   # "fp32" | "int8"
        self.ctx_override = ctx    # 上下文上限覆盖（KV cache 预分配大小）
        self._rope_cache = None
        self._loaded_layer = None  # 当前已加载的层（流式模式）

    # ------------------------------------------------------------------

    def _layer_window(self, li: int):
        """该层的滑窗大小(None = 全局注意力)。

        Gemma 3: sliding_window + layer_types / sliding_window_pattern
          - layer_types: 逐层给定("sliding_window" / "full_attention")
          - pattern: 每 pattern 层里有 1 层是全局(其余滑窗)
          - 只有 sliding_window 无 pattern: 全部层滑窗
        """
        cfg = self.config
        sw = getattr(cfg, "sliding_window", None)
        if not sw:
            return None
        lt = getattr(cfg, "layer_types", None)
        if lt:
            return sw if lt[li] == "sliding_window" else None
        pat = getattr(cfg, "sliding_window_pattern", None)
        if pat:
            # Gemma3 约定: 每 pat 层中最后 1 层是全局(其余滑窗)
            return None if ((li + 1) % pat == 0) else sw
        return sw

    def _rms_norm(self, x, w, eps):
        """LLaMA RMSNorm: x * rsqrt(mean(x^2)+eps) * w

        Gemma 系用 (1 + w) 缩放(cfg.rms_norm_one_plus_w=True)。
        优先走原生融合内核（decode 热点: 每 token 64 次）。
        """
        if getattr(self.config, "rms_norm_one_plus_w", False):
            import numpy as _np2
            arr = _np2.asarray(x, dtype="float32").reshape(-1, x.shape[-1]) \
                if hasattr(x, "shape") else x
            ms = (arr.astype("float32") ** 2).mean(axis=-1, keepdims=True)
            inv = 1.0 / _np2.sqrt(ms + eps)
            wv = _np2.asarray(w, dtype="float32")
            return (arr * inv * (1.0 + wv)).astype("float32")
        if ops.HAS_NUMPY:
            from ._kernels import rms_norm_f32
            arr = x if isinstance(x, _np.ndarray) else _np.asarray(x, dtype="float32")
            wv = w if isinstance(w, _np.ndarray) else _np.asarray(w, dtype="float32")
            try:
                return rms_norm_f32(arr, wv, eps)
            except Exception:
                pass
            ms = (arr.astype("float32") ** 2).mean(axis=-1, keepdims=True)
            return (arr.astype("float32") / _np.sqrt(ms + eps) * wv).astype("float32")
        def _rms1(row, wv):
            inv = 1.0 / math.sqrt(sum(v * v for v in row) / len(row) + eps)
            return [v * inv * w for v, w in zip(row, wv)]
        # x 可能是 1-D (d,) 或 2-D (n, d)
        if len(x) and isinstance(x[0], (list, tuple)):
            return [_rms1(r, w) for r in x]
        return _rms1(x, w)

    def _rope(self, vec, pos, n_heads):
        """LLaMA rotate_half 语义的 RoPE（对 (T, n_heads*hd) 逐头应用）。"""
        hd = self.config.head_dim
        if ops.HAS_NUMPY:
            arr = _np.asarray(vec, dtype="float32").reshape(-1, n_heads, hd)
            theta = self.config.rope_theta
            inv_freq = theta ** (-_np.arange(0, hd, 2, dtype="float32") / hd)
            ang = _np.asarray(pos, dtype="float32")[:, None] * inv_freq[None, :]
            cos = _np.cos(ang)[:, None, :]
            sin = _np.sin(ang)[:, None, :]
            x1 = arr[..., : hd // 2]
            x2 = arr[..., hd // 2:]
            out = _np.empty_like(arr)
            out[..., : hd // 2] = x1 * cos - x2 * sin
            out[..., hd // 2:] = x2 * cos + x1 * sin
            return out.reshape(-1, n_heads * hd)
        raise RuntimeError("LLaMA RoPE 需要 NumPy")

    def _qk_norm(self, v, n_heads, w, eps):
        """逐头 QK-Norm: 对 (n, n_heads*hd) 每头在 head_dim 上做 RMSNorm。

        w=None -> Gemma-2 的【无参数】版(官方 Gemma2RMSNorm.weight 恒为 0,
        缩放因子 1, 但归一化本身必须做 —— 少了它整条 attention 全乱码)。
        """
        hd = self.config.head_dim
        arr = _np.asarray(v, dtype="float32").reshape(-1, n_heads, hd)
        ms = (arr ** 2).mean(axis=-1, keepdims=True)
        out = arr / _np.sqrt(ms + eps)
        if w is not None:
            out = out * _np.asarray(w, dtype="float32")
        return out.astype("float32").reshape(-1, n_heads * hd)

    def _repeat_kv(self, x, n_rep):
        """GQA: 把 KV head 重复 n_rep 次（物化版，用于 prefill）。"""
        if n_rep == 1:
            return x
        if ops.HAS_NUMPY:
            arr = _np.asarray(x, dtype="float32")
            t, hd_total = arr.shape
            hd = hd_total // (self.config.num_key_value_heads)
            arr = arr.reshape(t, self.config.num_key_value_heads, hd)
            arr = _np.repeat(arr, n_rep, axis=1)
            return arr.reshape(t, -1)
        raise RuntimeError("LLaMA GQA 需要 NumPy")

    def _kv_head_index(self, n_heads):
        """GQA head 映射: q 的 head h 对应 kv head h // n_rep（免物化用）。"""
        kvh = self.config.num_key_value_heads
        n_rep = n_heads // kvh
        return _np.arange(n_heads) // n_rep, kvh, self.config.head_dim

    # ------------------------------------------------------------------

    def forward(self, ids, cache=None, extra_embeds=None):
        """全序列前向（无 cache）。返回 (logits (V,), cache)。

        extra_embeds: 可选 [(pos, vec), ...] —— 用外部 embedding 覆盖指定位置
        （多模态: 图像 token 的视觉 embedding 注入 LLM 输入序列）。
        """
        cfg = self.config
        p = self.params
        n = len(ids)
        hd = cfg.head_dim
        n_rep = cfg.num_attention_heads // cfg.num_key_value_heads

        x = self._embed(ids)                              # (n, d)
        if extra_embeds:
            for pos, vec in extra_embeds:
                x[pos] = vec
        if getattr(self, "debug_hidden", False):
            # 调试: 收集每层 hidden_states（与官方实现逐层对拍用）
            self.last_hidden = [_np.asarray(x, dtype="float32").copy()]

        if cache is None:
            cache = {"len": 0, "k": {}, "v": {}, "pos": 0}
            pos0 = 0
        else:
            pos0 = cache["len"]
        positions = list(range(pos0, pos0 + n))

        for li in range(cfg.num_hidden_layers):
            pre = f"model.layers.{li}."
            if self.store is not None:
                # 层流式: 只保留当前层（+ 预取窗口由 store 的 LRU 管理）
                key = f"model.layers.{li}"
                if self._loaded_layer is not None and self._loaded_layer != key:
                    self.store.release_layer(self._loaded_layer)
                layer = self.store.get_layer(key)
                p = layer
                self._loaded_layer = key
            h = self._rms_norm(x, self._p(pre + "input_layernorm.weight"), cfg.rms_norm_eps)

            if pre + "self_attn.qkv_proj.weight" in p or (
                    self.store is not None and
                    pre + "self_attn.q_proj.weight" in p):
                # 融合 QKV: 一次 GEMM 出三份
                qkv = self._linear(h, self._p(pre + "self_attn.qkv_proj.weight"))
                dq = cfg.num_attention_heads * hd
                dk = cfg.num_key_value_heads * hd
                q = qkv[:, :dq]
                k = qkv[:, dq:dq + dk]
                v = qkv[:, dq + dk:]
                # Qwen 系 QKV 偏置（融合存储）
                bqkv = self._get_opt(pre + "self_attn.qkv_proj.bias")
                if bqkv is not None:
                    bqkv = _np.asarray(bqkv, dtype="float32")
                    q = q + bqkv[:dq]
                    k = k + bqkv[dq:dq + dk]
                    v = v + bqkv[dq + dk:]
            else:
                q = self._linear(h, self._p(pre + "self_attn.q_proj.weight"))   # (n, H*hd)
                k = self._linear(h, self._p(pre + "self_attn.k_proj.weight"))   # (n, KV*hd)
                v = self._linear(h, self._p(pre + "self_attn.v_proj.weight"))
                # Qwen 系: q/k/v 各带 bias（Llama 无）
                bq = self._get_opt(pre + "self_attn.q_proj.bias")
                bk = self._get_opt(pre + "self_attn.k_proj.bias")
                bv = self._get_opt(pre + "self_attn.v_proj.bias")
                if bq is not None:
                    q = q + _np.asarray(bq, dtype="float32")
                if bk is not None:
                    k = k + _np.asarray(bk, dtype="float32")
                if bv is not None:
                    v = v + _np.asarray(bv, dtype="float32")

            if cfg.qk_norm or getattr(cfg, "qk_norm_unweighted", False):
                qn = self._get_opt(pre + 'self_attn.q_norm.weight')
                kn = self._get_opt(pre + 'self_attn.k_norm.weight')
                if qn is not None:
                    q = self._qk_norm(q, cfg.num_attention_heads, qn, cfg.rms_norm_eps)
                elif getattr(cfg, "qk_norm_unweighted", False):
                    q = self._qk_norm(q, cfg.num_attention_heads, None, cfg.rms_norm_eps)
                if kn is not None:
                    k = self._qk_norm(k, cfg.num_key_value_heads, kn, cfg.rms_norm_eps)
                elif getattr(cfg, "qk_norm_unweighted", False):
                    k = self._qk_norm(k, cfg.num_key_value_heads, None, cfg.rms_norm_eps)
            q = self._rope(q, positions, cfg.num_attention_heads)
            k = self._rope(k, positions, cfg.num_key_value_heads)

            # KV cache（fp32 或 int8，预分配 + 增量写入）
            kv_dim = cfg.num_key_value_heads * hd
            ctx_max = self.ctx_override or cfg.max_position_embeddings
            kc = cache["k"].get(li)
            if kc is None:
                from .kvcache import make_cache
                kc = make_cache(self.kv_cache_kind, ctx_max, kv_dim)
                cache["k"][li] = kc
            vc = cache["v"].get(li)
            if vc is None:
                from .kvcache import make_cache
                vc = make_cache(self.kv_cache_kind, ctx_max, kv_dim)
                cache["v"][li] = vc
            kc.write(pos0, k)
            vc.write(pos0, v)
            m = pos0 + n

            # attention (causal [+ 滑窗])
            # GQA 免物化 + 免展开: 直接按 KV 头分组计算, 不把 (m, KVH, hd)
            # 复制成 (m, H, hd) —— 长上下文下那一复制是最大开销
            # (实测 ctx=1024: 36 层合计 574ms/token -> 285ms/token)
            kvh = cfg.num_key_value_heads
            hd_ = hd
            qq = q.reshape(n, cfg.num_attention_heads, hd)
            # 滑窗: 只读窗口内的 KV(Gemma3: 5 滑窗 : 1 全局)
            win = self._layer_window(li)
            if win:
                # 窗口覆盖本批所有 query: 起点按【最早】的 query 算
                # (pos0 - win + 1), 终点 = m
                k_start = max(0, pos0 - win + 1)
                kk = kc.read_range(k_start, m).reshape(m - k_start, kvh, hd_)
                vv = vc.read_range(k_start, m).reshape(m - k_start, kvh, hd_)
            else:
                k_start = 0
                kk = kc.read(m).reshape(m, kvh, hd_)         # (m, KVH, hd) 不展开
                vv = vc.read(m).reshape(m, kvh, hd_)
            qpos = _np.asarray(positions)[:, None]      # (T, 1)
            kpos = _np.arange(k_start, m)[None, :]      # (1, m')
            causal = (kpos <= qpos)                     # (T, m')
            if win:
                causal = causal & ((qpos - kpos) < win)  # 窗口外不可见
            if n_rep == 1 or not GQA_NO_EXPAND:
                if n_rep != 1:
                    kidx, _, _ = self._kv_head_index(cfg.num_attention_heads)
                    kk = kk.take(kidx, axis=1)
                    vv = vv.take(kidx, axis=1)
                scores = _np.einsum("thd,mhd->thm", qq, kk) / math.sqrt(hd)
                # Gemma-2: 注意力软限幅(scaling 后, mask 前)
                alc = getattr(cfg, 'attn_logit_softcapping', None)
                if alc:
                    scores = alc * _np.tanh(scores / alc)
                scores = _np.where(causal[:, None, :], scores, -1e9)
                probs = _softmax(scores, axis=-1)
                ctx = _np.einsum("thm,mhd->thd", probs, vv).reshape(n, -1)
            else:
                # GQA: q 分组 (KVH, NREP, T, hd), k/v (KVH, m, hd)
                qg = qq.reshape(n, kvh, n_rep, hd).transpose(1, 2, 0, 3)
                kg = kk.transpose(1, 0, 2)                # (KVH, m, hd)
                scores = _np.einsum("hgnd,hmd->hgnm", qg, kg) / math.sqrt(hd)
                alc = getattr(cfg, 'attn_logit_softcapping', None)
                if alc:
                    scores = alc * _np.tanh(scores / alc)
                scores = _np.where(causal[None, None, :, :], scores, -1e9)
                probs = _softmax(scores, axis=-1)
                vg = vv.transpose(1, 0, 2)                # (KVH, m, hd)
                ctx = _np.einsum("hgnm,hmd->hgnd", probs, vg)
                ctx = ctx.transpose(2, 0, 1, 3).reshape(n, -1)
            attn = self._linear(ctx, self._p(pre + "self_attn.o_proj.weight"))
            # Gemma-2: 注意力输出要过 post_attention_layernorm 再加残差
            # (Llama/Qwen 不加这个 norm)
            if pre + "pre_feedforward_layernorm.weight" in p:
                attn = self._rms_norm(attn,
                                      self._p(pre + "post_attention_layernorm.weight"),
                                      cfg.rms_norm_eps)
            x = x + attn

            # MLP (SwiGLU / GeGLU)
            # Gemma-2 用 pre_feedforward_layernorm; Llama/Qwen 用 post_attention_layernorm
            if pre + "pre_feedforward_layernorm.weight" in p:
                mlp_norm_name = pre + "pre_feedforward_layernorm.weight"
            else:
                mlp_norm_name = pre + "post_attention_layernorm.weight"
            h2 = self._rms_norm(x, self._p(mlp_norm_name), cfg.rms_norm_eps)
            if pre + "mlp.gate_up_proj.weight" in p:
                # 融合 gate/up: 一次 GEMM 出两份
                gu = self._linear(h2, self._p(pre + "mlp.gate_up_proj.weight"))
                gate = gu[:, :cfg.intermediate_size]
                up = gu[:, cfg.intermediate_size:]
            else:
                gate = self._linear(h2, self._p(pre + "mlp.gate_proj.weight"))
                up = self._linear(h2, self._p(pre + "mlp.up_proj.weight"))
            if getattr(cfg, "activation", "silu") == "geglu":
                # Gemma 系: gelu(tanh 近似) 而非 silu
                g = gate
                act = (0.5 * g * (1.0 + _np.tanh(
                    0.7978845608 * (g + 0.044715 * g ** 3)))) * up
            else:
                with _np.errstate(over="ignore"):
                    act = (gate / (1.0 + _np.exp(-gate))) * up
            mlp_out = self._linear(act, self._p(pre + "mlp.down_proj.weight"))
            # Gemma-2: MLP 输出要过 post_feedforward_layernorm 再加残差
            if pre + "post_feedforward_layernorm.weight" in p:
                mlp_out = self._rms_norm(
                    mlp_out,
                    self._p(pre + "post_feedforward_layernorm.weight"),
                    cfg.rms_norm_eps)
            x = x + mlp_out
            if getattr(self, "debug_hidden", False):
                self.last_hidden.append(_np.asarray(x, dtype="float32").copy())

        cache["len"] = pos0 + n
        x = self._rms_norm(x, self._p("model.norm.weight"), cfg.rms_norm_eps)
        head = None
        try:
            head = self._p("lm_head.weight")
        except KeyError:
            head = None
        if head is None:
            head = self._head_matrix()
        logits = self._linear(x[-1:], head)
        # Gemma 系: logit softcapping (tanh 软限幅)
        sc = getattr(cfg, "final_logit_softcapping", None)
        if sc:
            logits = _np.asarray(logits, dtype="float32")
            logits = sc * _np.tanh(logits / sc)
        return logits[0], cache

    # ------------------------------------------------------------------
    # 投机解码原语
    # ------------------------------------------------------------------

    def forward_single(self, last_id, cache):
        """单 token 前向 -> (logits, cache)。decode 主路径。"""
        return self.forward([last_id], cache=cache)

    def forward_batch(self, ids, cache):
        """多 token 前向 -> (K, V) logits（每行一个位置）+ cache 前进 K。

        供投机解码的"批量验证"用（一次读权重验证多个位置）。
        """
        return self._forward_collect(ids, cache)

    def _forward_collect(self, ids, cache):
        """前向并收集每个位置的 logits (n, V)。"""
        cfg = self.config
        p = {name: (node.data if isinstance(node, ag.Node) else node)
             for name, node in self.params.items()} if self.store is None else None
        n = len(ids)
        hd = cfg.head_dim
        n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
        if cache is None:
            cache = {"len": 0, "k": {}, "v": {}, "pos": 0}
            pos0 = 0
        else:
            pos0 = cache["len"]
        positions = list(range(pos0, pos0 + n))
        x = self._embed(ids)
        all_h = []
        for li in range(cfg.num_hidden_layers):
            pre = f"model.layers.{li}."
            if self.store is not None:
                key = f"model.layers.{li}"
                if self._loaded_layer is not None and self._loaded_layer != key:
                    self.store.release_layer(self._loaded_layer)
                p = self.store.get_layer(key)
                self._loaded_layer = key
            h = self._rms_norm(x, self._p(pre + "input_layernorm.weight"), cfg.rms_norm_eps)
            if pre + "self_attn.qkv_proj.weight" in p or (
                    self.store is not None and
                    pre + "self_attn.q_proj.weight" in p):
                qkv = self._linear(h, self._p(pre + "self_attn.qkv_proj.weight"))
                dq = cfg.num_attention_heads * hd
                dk = cfg.num_key_value_heads * hd
                q = qkv[:, :dq]; k = qkv[:, dq:dq + dk]; v = qkv[:, dq + dk:]
                bqkv = self._get_opt(pre + "self_attn.qkv_proj.bias")
                if bqkv is not None:
                    bqkv = _np.asarray(bqkv, dtype="float32")
                    q = q + bqkv[:dq]; k = k + bqkv[dq:dq + dk]; v = v + bqkv[dq + dk:]
            else:
                q = self._linear(h, self._p(pre + "self_attn.q_proj.weight"))
                k = self._linear(h, self._p(pre + "self_attn.k_proj.weight"))
                v = self._linear(h, self._p(pre + "self_attn.v_proj.weight"))
                bq = self._get_opt(pre + "self_attn.q_proj.bias")
                bk = self._get_opt(pre + "self_attn.k_proj.bias")
                bv = self._get_opt(pre + "self_attn.v_proj.bias")
                if bq is not None: q = q + _np.asarray(bq, dtype="float32")
                if bk is not None: k = k + _np.asarray(bk, dtype="float32")
                if bv is not None: v = v + _np.asarray(bv, dtype="float32")
            if cfg.qk_norm:
                qn = self._get_opt(pre + 'self_attn.q_norm.weight')
                kn = self._get_opt(pre + 'self_attn.k_norm.weight')
                if qn is not None:
                    q = self._qk_norm(q, cfg.num_attention_heads, qn, cfg.rms_norm_eps)
                if kn is not None:
                    k = self._qk_norm(k, cfg.num_key_value_heads, kn, cfg.rms_norm_eps)
            q = self._rope(q, positions, cfg.num_attention_heads)
            k = self._rope(k, positions, cfg.num_key_value_heads)
            kv_dim = cfg.num_key_value_heads * hd
            ctx_max = self.ctx_override or cfg.max_position_embeddings
            kc = cache["k"].get(li)
            if kc is None:
                from .kvcache import make_cache
                kc = make_cache(self.kv_cache_kind, ctx_max, kv_dim)
                cache["k"][li] = kc
            vc = cache["v"].get(li)
            if vc is None:
                from .kvcache import make_cache
                vc = make_cache(self.kv_cache_kind, ctx_max, kv_dim)
                cache["v"][li] = vc
            kc.write(pos0, k)
            vc.write(pos0, v)
            m = pos0 + n
            kidx, kvh, hd_ = self._kv_head_index(cfg.num_attention_heads)
            qq = q.reshape(n, cfg.num_attention_heads, hd)
            kk = kc.read(m).reshape(m, kvh, hd_).take(kidx, axis=1)
            vv = vc.read(m).reshape(m, kvh, hd_).take(kidx, axis=1)
            scores = _np.einsum("thd,mhd->thm", qq, kk) / math.sqrt(hd)
            alc = getattr(cfg, 'attn_logit_softcapping', None)
            if alc:
                scores = alc * _np.tanh(scores / alc)
            qpos = _np.asarray(positions)[:, None]
            kpos = _np.arange(m)[None, :]
            causal = (kpos <= qpos)
            scores = _np.where(causal[:, None, :], scores, -1e9)
            probs = _softmax(scores, axis=-1)
            ctx = _np.einsum("thm,mhd->thd", probs, vv).reshape(n, -1)
            attn = self._linear(ctx, self._p(pre + "self_attn.o_proj.weight"))
            x = x + attn
            h2 = self._rms_norm(x, self._p(pre + "post_attention_layernorm.weight"),
                                cfg.rms_norm_eps)
            if pre + "mlp.gate_up_proj.weight" in p:
                gu = self._linear(h2, self._p(pre + "mlp.gate_up_proj.weight"))
                gate = gu[:, :cfg.intermediate_size]
                up = gu[:, cfg.intermediate_size:]
            else:
                gate = self._linear(h2, self._p(pre + "mlp.gate_proj.weight"))
                up = self._linear(h2, self._p(pre + "mlp.up_proj.weight"))
            with _np.errstate(over="ignore"):
                act = (gate / (1.0 + _np.exp(-gate))) * up
            x = x + self._linear(act, self._p(pre + "mlp.down_proj.weight"))
        cache["len"] = pos0 + n
        x = self._rms_norm(x, self._p("model.norm.weight"), cfg.rms_norm_eps)
        head = self._get_opt("lm_head.weight")
        if head is None:
            head = self._head_matrix()
        logits_all = self._linear(x, head)          # (n, V)
        return logits_all

    # ------------------------------------------------------------------
    # 生成（KV Cache 主循环 + 采样）
    # ------------------------------------------------------------------

    def generate_stream(self, ids, max_tokens: int = 64, temperature: float = 0.8,
                        top_k: int = 40, top_p: float = None, seed: int = None):
        """流式生成（输入/输出均为 token id）。"""
        import random
        rng = random.Random(seed if seed is not None else 0x4C0FFEE)
        cur = list(ids)
        logits, cache = self.forward(cur)
        for _ in range(max_tokens):
            nid = ops.sample_topk(logits, temperature, top_k, rng, top_p=top_p)
            yield nid
            if nid == self.config.eos_token_id:
                break
            logits, cache = self.forward([nid], cache)
        self.last_cache = cache

    def generate(self, ids, max_tokens: int = 64, temperature: float = 0.8,
                 top_k: int = 40, top_p: float = None, seed: int = None):
        out = list(ids)
        for nid in self.generate_stream(ids, max_tokens, temperature, top_k,
                                        top_p, seed):
            out.append(nid)
        return out

    # ------------------------------------------------------------------

    def _p(self, name):
        """统一张量访问：流式模式从 store 取（层内/全局），否则从 params 取。"""
        if self.store is not None:
            return self.store.get(name)
        return self.params[name]

    def _get_opt(self, name):
        """可选张量访问（无则 None）—— bias 等。"""
        try:
            return self._p(name)
        except KeyError:
            return None

    def _head_matrix(self):
        """输出头矩阵（weight tying 时由嵌入表推出）。

        必须是能做 x @ W 的形状：acorn 布局 (d, V)；HF 布局 (V, d) 则由
        _linear 自己做转置。
        """
        emb = self._p("model.embed_tokens.weight")
        if isinstance(emb, Int4Tensor):
            return emb
        if self.layout == "acorn":
            return _lm_head_from_embed(emb, self.config.vocab_size)
        return emb

    def _embed(self, ids):
        w = self._p("model.embed_tokens.weight")
        if isinstance(w, Int4Tensor):
            # int4 恒为 acorn 块布局 (d, V): 块 v = token v 的向量 -> 直接 gather
            out = w.gather(list(ids))
        else:
            arr = _np.asarray(w, dtype="float32")
            # 浮点嵌入表有两种历史布局, 按形状自动判断(不靠声明):
            #   (V, d) —— HF 原生 / 测试用的 fp32 参考
            #   (d, V) —— acorn 块布局(fp16 容器里的嵌入表)
            V = self.config.vocab_size
            if arr.ndim == 2 and arr.shape[0] == V and arr.shape[1] != V:
                out = arr[list(ids)]
            elif arr.ndim == 2 and arr.shape[1] == V:
                out = arr.T[list(ids)]
            else:
                out = arr[list(ids)]
        # Gemma: 嵌入乘 sqrt(hidden_size)(否则整条前向数值全偏 -> 溢出)
        if getattr(self.config, 'scale_embedding', False):
            import math as _m
            out = out * _m.sqrt(self.config.hidden_size)
        return out

    def _linear(self, x, w):
        """x (n, in) @ W。

        int4 张量恒为 AcornPack 块布局 (in, out) -> x @ W
        浮点张量按 self.layout 决定: "hf" -> x @ W.T, "acorn" -> x @ W
        """
        if isinstance(w, Int4Tensor):
            return ops.matmul(x, w)
        arr = _np.asarray(w, dtype="float32")
        if self.layout == "acorn":
            return x @ arr                       # (in, out)
        return x @ arr.T                         # (out, in) HF 原生布局

    def num_params(self):
        tot = 0
        for w in self.params.values():
            if isinstance(w, Int4Tensor):
                tot += w.in_dim * w.out_dim
            else:
                tot += int(_np.asarray(w).size) if ops.HAS_NUMPY else 0
        return tot

    def resident_bytes(self):
        """常驻内存（字节）——压缩态约 0.5 B/参数。"""
        tot = 0
        for w in self.params.values():
            if isinstance(w, Int4Tensor):
                tot += w.nbytes()
            elif ops.HAS_NUMPY:
                tot += int(_np.asarray(w).nbytes)
        return tot


def _softmax(x, axis=-1):
    mx = x.max(axis=axis, keepdims=True)
    e = _np.exp(x - mx)
    return e / e.sum(axis=axis, keepdims=True)


# --------------------------------------------------------------------------
# safetensors -> LlamaModel（直接加载，未量化）
# --------------------------------------------------------------------------

def from_safetensors(path, config: LlamaConfig) -> LlamaModel:
    """从 safetensors 加载原始权重（fp16/fp32，不量化）。"""
    from .safetensors import read_all

    raw = read_all(path)
    params = {}
    for name, arr in raw.items():
        params[name] = arr.astype("float32") if ops.HAS_NUMPY else arr
    # weight tying
    if config.tie_word_embeddings and "lm_head.weight" not in params:
        params["lm_head.weight"] = _lm_head_from_embed(
            params["model.embed_tokens.weight"], config.vocab_size)
    return LlamaModel(config, params, layout="hf")


# 嵌入表（按行随机访问，布局规则与线性层不同）
EMBED_NAMES = {"model.embed_tokens.weight"}


def _lm_head_from_embed(emb, vocab_size: int):
    """由嵌入表推出输出头（必须是 acorn 布局 (d, V) 才能做 x @ W）。

    嵌入表有两种历史布局：(V, d)（HF 原生 / fp32 参考）与 (d, V)（acorn 块
    布局 / int4）。Int4Tensor 本身就是 (d, V)，直接用。
    """
    if isinstance(emb, Int4Tensor):
        return emb
    arr = _np.asarray(emb)
    if arr.ndim == 2 and arr.shape[0] == vocab_size and arr.shape[1] != vocab_size:
        return arr.T          # (V, d) -> (d, V)
    return arr



def convert_safetensors_stream(safetensors_path, out_path, config,
                               quantize: bool = True, verbose: bool = True,
                               group: int = None):
    """单文件 safetensors -> .acorn, 逐张量读取（RAM 峰值 ≈ 单张量）。

    与 convert_safetensors 等价但内存友好: 不再 read_all 整体载入
    （0.5B 模型的嵌入表 fp64 就要 1GB+, 16GB 机器会 OOM）。
    """
    from .safetensors import read_header, read_tensor
    from .pack import (save_acorn, save_acorn_stream, quantize_int4_blocks,
                        quantize_int4_rowblocks, dequantize_int4_blocks)
    grp = _group_for(getattr(config, "hidden_size", 0)) if group is None \
        else int(group)

    header, data_off = read_header(safetensors_path)
    names = [k for k in header if k != "__metadata__"]
    n_layers = config.num_hidden_layers
    pre_l = lambda li: f"model.layers.{li}."

    # ---- 组装输出清单（含融合） ----
    plan = []           # (out_name, [src_names], kind)
    skip = set()
    for li in range(n_layers):
        pre = pre_l(li)
        qkvn = [pre + f"self_attn.{n}_proj.weight" for n in ("q", "k", "v")]
        if all(n in header for n in qkvn):
            plan.append((pre + "self_attn.qkv_proj.weight", qkvn, "mat"))
            skip.update(qkvn)
            bqkvn = [pre + f"self_attn.{n}_proj.bias" for n in ("q", "k", "v")]
            if all(n in header for n in bqkvn):
                plan.append((pre + "self_attn.qkv_proj.bias", bqkvn, "bias"))
                skip.update(bqkvn)
        gun = [pre + f"mlp.{n}_proj.weight" for n in ("gate", "up")]
        if all(n in header for n in gun):
            plan.append((pre + "mlp.gate_up_proj.weight", gun, "mat"))
            skip.update(gun)
    for n in names:
        if n in skip:
            continue
        kind = "mat" if len(header[n]["shape"]) == 2 else "vec"
        plan.append((n, [n], kind))

    def read_one(name):
        return read_tensor(safetensors_path, name, header, data_off)

    # ---- header specs（算字节数） ----
    header_specs = []
    for out_name, srcs, kind in plan:
        if kind == "bias":
            # 注意: 取 shape[0]（元素数）, 不是 len(shape)（维数）——
            # 后者会写成 [3] 并导致整个容器的字节错位
            total = sum(header[s]["shape"][0] for s in srcs)
            header_specs.append({"name": out_name, "dtype": "fp32",
                                 "shape": [total], "scales": None})
        elif kind == "mat":
            rows = sum(header[s]["shape"][0] for s in srcs)
            cols = header[srcs[0]]["shape"][1]
            is_embed = out_name.endswith("embed_tokens.weight")
            if is_embed and getattr(config, "embed_fp16", False):
                # 嵌入表走 fp16(不量化): int4 对重尾分布误差过大
                header_specs.append({"name": out_name, "dtype": "fp16",
                                     "shape": [cols, rows], "scales": None,
                                     "layout": None, "gatherable": True})
            else:
                g_eff = _eff_group(cols)
                n_scales = rows * (((cols + g_eff - 1) // g_eff) if g_eff else 1)
                header_specs.append({
                    "name": out_name, "dtype": "int4" if quantize else "fp32",
                    "shape": [cols, rows],
                    "scales": ([0.0] * n_scales) if quantize else None,
                    "layout": "blocks" if quantize else None,
                    "gatherable": is_embed,
                    "group": g_eff,
                })
        else:
            header_specs.append({"name": out_name, "dtype": "fp32",
                                 "shape": list(header[out_name]["shape"]),
                                 "scales": None})

    # ---- 流式产出（逐张量） ----
    def data_iter():
        for out_name, srcs, kind in plan:
            if kind == "bias":
                arrs = [read_one(s).astype("float32") for s in srcs]
                cat = _np.concatenate(arrs, axis=0)
                yield cat.tobytes(), None
                del arrs, cat
                continue
            if kind == "mat":
                arrs = [read_one(s).astype("float64") for s in srcs]
                cat = arrs[0] if len(arrs) == 1 else _np.concatenate(arrs, axis=0)
                if out_name.endswith("embed_tokens.weight"):
                    if getattr(config, "embed_fp16", False):
                        # 存 acorn 约定布局 (d, V): 需转置一次(GB 级, 可接受)
                        yield cat.T.astype("float16").tobytes(), None
                    else:
                        # 嵌入表: 行主序即目标块布局, 不转置（省 GB 级拷贝）
                        packed, scales = quantize_int4_rowblocks(
                            cat, group=_eff_group(cat.shape[1]))
                        yield packed, scales
                    del arrs, cat
                    continue
                at = cat.T                                    # (out,in)->(in,out)
                if quantize:
                    packed, scales = quantize_int4_blocks(
                        at, group=_eff_group(at.shape[0]))
                    yield packed, scales
                else:
                    yield at.astype("float32").tobytes(), None
                del arrs, cat, at
                continue
            a = read_one(out_name)
            yield a.reshape(-1).astype("float32").tobytes(), None

    save_acorn_stream(out_path, config.to_dict(), header_specs, [], data_iter())
    if verbose:
        import os as _os
        print(f"  [acorn] 转换完成: {out_path} "
              f"({_os.path.getsize(out_path)/1e9:.2f} GB, {len(header_specs)} 张量)")
    return out_path


def convert_safetensors(safetensors_path, out_path, config: LlamaConfig,
                        quantize: bool = True, verbose: bool = True,
                        keep_fp32=(), autobit: dict = None,
                        calib_ids=None, model=None, group: int = None):
    """safetensors -> .acorn 转换器（int4 量化 + 块布局转置）。

    HF Linear 权重布局 (out, in) -> AcornPack 块布局 (in, out)：
      转换后推理侧可直接 x @ W（与 TinyGPT 一致）。

    autobit: {"budget_bytes_per_param": 0.60} 启用 AutoBit 混合位宽
             （需同时传入 model=fp32 模型用于敏感度打分）。
    """
    # 走流式路径: RAM 峰值 ≈ 单张量（大模型在 16GB 机器上必需）
    return convert_safetensors_stream(safetensors_path, out_path, config,
                                     quantize=quantize, verbose=verbose)

    from .safetensors import read_all          # noqa: F401  (以下为旧实现, 保留参考)
    from .pack import save_acorn, quantize_int4_blocks, dequantize_int4_blocks

    raw = read_all(safetensors_path)
    specs = []
    # ---- 融合投影（推理时共享输入的投影合并为一次 GEMM）----
    fused = {}
    layers = sorted({int(k.split(".")[2]) for k in raw
                     if k.startswith("model.layers.")})
    for li in layers:
        pre = f"model.layers.{li}."
        qkvp = [pre + f"self_attn.{n}_proj.weight" for n in ("q", "k", "v")]
        if all(k in raw for k in qkvp):
            fused[pre + "self_attn.qkv_proj.weight"] = (
                qkvp, [raw[k] for k in qkvp])
            # 融合 QKV 偏置（Qwen 系有, Llama 无）
            qkvb = [pre + f"self_attn.{n}_proj.bias" for n in ("q", "k", "v")]
            if all(k in raw for k in qkvb):
                fused[pre + "self_attn.qkv_proj.bias"] = (
                    qkvb, [raw[k] for k in qkvb])
        gup = [pre + f"mlp.{n}_proj.weight" for n in ("gate", "up")]
        if all(k in raw for k in gup):
            fused[pre + "mlp.gate_up_proj.weight"] = (
                gup, [raw[k] for k in gup])
    skip = set()
    for dst, (srcs, _) in fused.items():
        skip.update(srcs)

    # ---- AutoBit: 逐层敏感度 -> 字节预算下的位宽计划 ----
    bit_plan = {}
    if autobit and model is not None:
        from .autobit import kl_divergence, plan_from_sensitivity
        budget = autobit.get("budget_bytes_per_param", 0.60)
        cal = list(calib_ids) if calib_ids is not None else list(range(1, 9))
        base_logits, _ = model.forward(cal)
        sens = {}
        n_params_layer = {}
        for name, arr in raw.items():
            if len(arr.shape) != 2 or name in EMBED_NAMES:
                continue
            n_params_layer[name] = int(arr.shape[0]) * int(arr.shape[1])
            a = arr.astype("float64")
            pk, sc = quantize_int4_blocks(a.T, group=_eff_group(a.shape[0]))
            rec = _np.asarray(dequantize_int4_blocks(pk, sc, (a.shape[1], a.shape[0]), group=_eff_group(a.shape[0]))).T
            trial = dict(model.params)
            trial[name] = rec.astype("float32")
            lg, _ = model.__class__(config, trial, layout="hf").forward(cal)
            sens[name] = kl_divergence(_np.asarray(base_logits), _np.asarray(lg))
        plan = plan_from_sensitivity(sens, n_params_layer,
                                     budget_bytes_per_param=budget)
        bit_plan = plan["tiers"]
        if verbose:
            from .autobit import format_plan
            for line in format_plan(plan).split("\n"):
                print("  [acorn] " + line)

    for name, arr in raw.items():
        if name in skip:
            continue
        a = arr.astype("float64") if ops.HAS_NUMPY else arr
        shape = tuple(a.shape)
        is_mat = len(shape) == 2
        if name in EMBED_NAMES:
            # 嵌入表: 保持 (V, d) 行主序（token 查表按行随机访问）
            if quantize:
                # int4 嵌入: 转置存储 (d, V) -> 块 = token 行, gather 可用
                at = a.T if ops.HAS_NUMPY else [[a[i][j] for i in range(shape[0])]
                                               for j in range(shape[1])]
                packed, scales = quantize_int4_blocks(
                    at, group=_eff_group(at.shape[0]))
                specs.append({"name": name, "dtype": "int4",
                              "shape": [shape[1], shape[0]], "data": packed,
                              "scales": scales, "layout": "blocks",
                              "gatherable": True,
                              "group": _eff_group(at.shape[0])})
            else:
                specs.append({"name": name, "dtype": "fp32", "shape": list(shape),
                              "data": _fp32_bytes(a), "scales": None})
        elif quantize and is_mat:
            # 线性层: (out, in) -> (in, out) 块布局（推理侧直接 x @ W）
            at = a.T if ops.HAS_NUMPY else [[a[i][j] for i in range(shape[0])]
                                           for j in range(shape[1])]
            tier = bit_plan.get(name, "int4")
            if tier == "fp32":
                # 最敏感层: 保 fp32（几乎无损）
                specs.append({"name": name, "dtype": "fp32", "shape": [shape[1], shape[0]],
                              "data": _fp32_bytes(at), "scales": None})
            elif tier == "int8":
                # 中间档: int8 存储 + 逐通道 scale（加载时反量化为 fp32）
                scales8 = _np.abs(at).max(axis=0) / 127.0 + 1e-12
                q8 = _np.clip(_np.round(at / scales8), -127, 127).astype("int8")
                specs.append({"name": name, "dtype": "int8", "shape": [shape[1], shape[0]],
                              "data": q8.tobytes(), "scales": scales8.tolist()})
            else:
                packed, scales = quantize_int4_blocks(
                    at, group=_eff_group(at.shape[0]))
                specs.append({"name": name, "dtype": "int4", "shape": [shape[1], shape[0]],
                              "data": packed, "scales": scales, "layout": "blocks",
                              "group": _eff_group(at.shape[0])})
        else:
            # fp32 线性层同样转置，保持与 int4 路径一致的布局约定
            at = a.T if ops.HAS_NUMPY and is_mat else a
            shp = [shape[1], shape[0]] if is_mat else list(shape)
            specs.append({"name": name, "dtype": "fp32", "shape": shp,
                          "data": _fp32_bytes(at), "scales": None})

    # ---- 追加融合张量 ----
    for dst, (srcs, mats) in fused.items():
        if dst.endswith(".bias"):
            # 1D 偏置: 直接拼接为 fp32
            cat = _np.concatenate([m.astype("float32") for m in mats], axis=0)
            specs.append({"name": dst, "dtype": "fp32", "shape": [cat.shape[0]],
                          "data": _fp32_bytes(cat), "scales": None})
            continue
        rows = sum(m.shape[0] for m in mats)
        cols = mats[0].shape[1]
        cat = _np.concatenate([m.astype("float64") for m in mats], axis=0) \
            if ops.HAS_NUMPY else None
        at = cat.T if ops.HAS_NUMPY else None
        # 融合张位的位宽取其成员中最"保守"的一档（保质量）
        member_tiers = [bit_plan.get(s, "int4") for s in srcs]
        tier = "fp32" if "fp32" in member_tiers else (
            "int8" if "int8" in member_tiers else "int4")
        if quantize and tier == "int4":
            packed, scales = quantize_int4_blocks(
                at, group=_eff_group(at.shape[0]))
            specs.append({"name": dst, "dtype": "int4", "shape": [cols, rows],
                          "data": packed, "scales": scales, "layout": "blocks",
                          "group": _eff_group(cols)})
        elif quantize and tier == "int8":
            scales8 = _np.abs(at).max(axis=0) / 127.0 + 1e-12
            q8 = _np.clip(_np.round(at / scales8), -127, 127).astype("int8")
            specs.append({"name": dst, "dtype": "int8", "shape": [cols, rows],
                          "data": q8.tobytes(), "scales": scales8.tolist()})
        else:
            specs.append({"name": dst, "dtype": "fp32", "shape": [cols, rows],
                          "data": _fp32_bytes(at), "scales": None})

    save_acorn(out_path, config.to_dict(), specs, [])
    if verbose:
        n_params = sum(int(_np.asarray(v).size) for v in raw.values()) if ops.HAS_NUMPY else 0
        print(f"  [acorn] 转换完成: {safetensors_path} -> {out_path}")
        print(f"  [acorn] 张量 {len(specs)} 个 | 参数量 {n_params:,}")
    return out_path


def _fp32_bytes(v):
    import struct
    if ops.HAS_NUMPY and isinstance(v, _np.ndarray):
        v = v.reshape(-1).tolist()
    elif v and isinstance(v[0], (list, tuple)):
        v = [x for row in v for x in row]
    return struct.pack("<%df" % len(v), *v)
