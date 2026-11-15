"""
test_v12.py — Qwen3 架构 + 分片转换自测
=========================================
  1. QK-Norm 数值正确性: 启用 qk_norm 的 LLaMA 前向 vs 独立参考实现
  2. 分片转换: 多文件 safetensors -> .acorn 与单文件转换结果一致
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import llama as llama_mod  # noqa: E402
from acorn import safetensors as st  # noqa: E402

import numpy as np  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def build_qwen3_weights(cfg, seed=7):
    rng = np.random.default_rng(seed)
    d, H, KVH = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    hd = cfg.head_dim
    w = {"model.embed_tokens.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.02),
         "model.norm.weight": np.ones(d),
         "lm_head.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.02)}
    for li in range(cfg.num_hidden_layers):
        pre = f"model.layers.{li}."
        w[pre + "input_layernorm.weight"] = np.ones(d)
        w[pre + "post_attention_layernorm.weight"] = np.ones(d)
        w[pre + "self_attn.q_proj.weight"] = rng.standard_normal((H * hd, d)) * 0.05
        w[pre + "self_attn.k_proj.weight"] = rng.standard_normal((KVH * hd, d)) * 0.05
        w[pre + "self_attn.v_proj.weight"] = rng.standard_normal((KVH * hd, d)) * 0.05
        w[pre + "self_attn.o_proj.weight"] = rng.standard_normal((d, H * hd)) * 0.05
        # Qwen3 特有: q_norm / k_norm（head_dim 维）
        w[pre + "self_attn.q_norm.weight"] = rng.standard_normal(hd) * 0.2 + 1.0
        w[pre + "self_attn.k_norm.weight"] = rng.standard_normal(hd) * 0.2 + 1.0
        w[pre + "mlp.gate_proj.weight"] = rng.standard_normal((cfg.intermediate_size, d)) * 0.05
        w[pre + "mlp.up_proj.weight"] = rng.standard_normal((cfg.intermediate_size, d)) * 0.05
        w[pre + "mlp.down_proj.weight"] = rng.standard_normal((d, cfg.intermediate_size)) * 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}


def ref_qwen3_forward(w, cfg, ids):
    """独立参考实现（含 QK-Norm, rotate_half RoPE, GQA, SwiGLU）。"""
    d, H, KVH = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    hd = cfg.head_dim
    L, FFN = cfg.num_hidden_layers, cfg.intermediate_size
    n_rep = H // KVH
    eps = cfg.rms_norm_eps
    T = len(ids)

    def rms(x, g, axis=-1):
        ms = (x ** 2).mean(axis=axis, keepdims=True)
        return x / np.sqrt(ms + eps) * g

    def rope(x, n_heads):
        arr = x.reshape(-1, n_heads, hd)
        inv = cfg.rope_theta ** (-np.arange(0, hd, 2, dtype=np.float64) / hd)
        ang = np.arange(T, dtype=np.float64)[:, None] * inv[None, :]
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        x1, x2 = arr[..., :hd // 2], arr[..., hd // 2:]
        out = np.empty_like(arr)
        out[..., :hd // 2] = x1 * cos - x2 * sin
        out[..., hd // 2:] = x2 * cos + x1 * sin
        return out.reshape(T, -1)

    x = w["model.embed_tokens.weight"][ids].astype(np.float64)
    mask3 = np.tril(np.ones((T, T)))[:, None, :]
    for li in range(L):
        pre = f"model.layers.{li}."
        h = rms(x, w[pre + "input_layernorm.weight"].astype(np.float64))
        q = h @ w[pre + "self_attn.q_proj.weight"].astype(np.float64).T
        k = h @ w[pre + "self_attn.k_proj.weight"].astype(np.float64).T
        v = h @ w[pre + "self_attn.v_proj.weight"].astype(np.float64).T
        # QK-Norm（逐头 head_dim）
        q = rms(q.reshape(T, H, hd), w[pre + "self_attn.q_norm.weight"].astype(np.float64)).reshape(T, -1)
        k = rms(k.reshape(T, KVH, hd), w[pre + "self_attn.k_norm.weight"].astype(np.float64)).reshape(T, -1)
        q = rope(q, H)
        k = rope(k, KVH)
        kt = np.repeat(k.reshape(T, KVH, hd), n_rep, axis=1).reshape(T, H * hd)
        vt = np.repeat(v.reshape(T, KVH, hd), n_rep, axis=1).reshape(T, H * hd)
        sc = np.einsum("thd,mhd->thm", q.reshape(T, H, hd),
                       kt.reshape(T, H, hd)) / math.sqrt(hd)
        sc = sc * mask3 - 1e9 * (1 - mask3)
        pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        ctx = np.einsum("thm,mhd->thd", pr, vt.reshape(T, H, hd)).reshape(T, -1)
        x = x + ctx @ w[pre + "self_attn.o_proj.weight"].astype(np.float64).T
        h2 = rms(x, w[pre + "post_attention_layernorm.weight"].astype(np.float64))
        gate = h2 @ w[pre + "mlp.gate_proj.weight"].astype(np.float64).T
        up = h2 @ w[pre + "mlp.up_proj.weight"].astype(np.float64).T
        x = x + ((gate / (1 + np.exp(-gate))) * up) @ \
            w[pre + "mlp.down_proj.weight"].astype(np.float64).T
    x = rms(x, w["model.norm.weight"].astype(np.float64))
    return x[-1:] @ w["lm_head.weight"].astype(np.float64).T


def test_qwen3_numerics():
    cfg = llama_mod.LlamaConfig(
        vocab_size=64, hidden_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=96,
        max_position_embeddings=64, rope_theta=1000000.0, qk_norm=True)
    w = build_qwen3_weights(cfg)
    ids = [1, 5, 9, 13]
    model = llama_mod.LlamaModel(cfg, dict(w))
    logits, _ = model.forward(ids)
    ref = ref_qwen3_forward(w, cfg, ids)[0]
    rel = float(np.abs(np.asarray(logits) - ref).max() /
                (np.abs(ref).max() + 1e-12))
    assert rel < 1e-4, f"Qwen3 数值偏差 {rel}"
    ok("Qwen3 (QK-Norm) 数值正确性", True, f"(vs 独立参考, rel={rel:.2e})")


def test_sharded_convert():
    cfg = llama_mod.LlamaConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        max_position_embeddings=64)
    w = build_qwen3_weights(
        llama_mod.LlamaConfig(vocab_size=64, hidden_size=32,
                              num_hidden_layers=2, num_attention_heads=4,
                              num_key_value_heads=2, intermediate_size=64,
                              qk_norm=True), seed=9)
    # 写成 2 个分片 + index
    os.makedirs("t_shard", exist_ok=True)
    keys = sorted(w.keys())
    half = len(keys) // 2
    st.write_safetensors("t_shard/shard0.safetensors",
                         {k: w[k] for k in keys[:half]})
    st.write_safetensors("t_shard/shard1.safetensors",
                         {k: w[k] for k in keys[half:]})
    with open("t_shard/model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": {k: ("shard0.safetensors" if i < half
                                      else "shard1.safetensors")
                                  for i, k in enumerate(keys)}}, f)

    from acorn.shard import convert_sharded
    cfg2 = llama_mod.LlamaConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        max_position_embeddings=64, qk_norm=True)
    convert_sharded("t_shard", "t_shard.acorn", cfg2, verbose=False)

    m = acorn.load("t_shard.acorn")
    ids = [2, 6, 10]
    lg = np.asarray(m.forward(ids))

    # 参考: 单文件直接前向
    ref_model = llama_mod.LlamaModel(cfg2, dict(w))
    ref, _ = ref_model.forward(ids)
    rel = float(np.abs(lg - np.asarray(ref)).max() /
                (np.abs(ref).max() + 1e-12))
    assert rel < 0.6, f"分片转换偏差过大 {rel}"
    ok("分片流式转换", True, f"(2 分片 -> .acorn, 量化后 rel={rel:.3f})")
    import shutil
    shutil.rmtree("t_shard")
    os.remove("t_shard.acorn")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.12 Qwen3/分片自测")
    test_qwen3_numerics()
    test_sharded_convert()
    print(f"\n全部通过 ({PASS} 项)")
