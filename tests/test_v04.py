"""
test_v04.py — 真实模型接入自测 (v0.4)
======================================
运行: python tests/test_v04.py

覆盖:
  1. safetensors 读写 round-trip（零依赖实现）
  2. LLaMA 数值正确性: 框架实现 vs 独立参考实现（逐层数值对照）
  3. 转换器: safetensors -> .acorn（int4 量化 + 布局转置）
  4. 量化后 LLaMA 仍与参考一致（量化误差内）
  5. KV Cache 增量 == 全前向（真实 LLaMA 路径）
  6. RoPE 两种语义: interleaved vs half（接真模型暴露的差异）
  7. BPE 分词器 round-trip + 特殊 token
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import _ops as ops  # noqa: E402
from acorn import llama as llama_mod  # noqa: E402
from acorn import safetensors as st  # noqa: E402
from acorn.tokenizer import BPETokenizer  # noqa: E402

import numpy as np  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


# --------------------------------------------------------------------------
# 独立参考实现（不复用 acorn 代码，用于交叉验证）
# --------------------------------------------------------------------------

def ref_rms_norm(x, w, eps):
    ms = (x ** 2).mean(axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * w


def ref_rope(x, pos, n_heads, head_dim, theta=10000.0):
    """LLaMA rotate_half 语义。"""
    arr = x.reshape(-1, n_heads, head_dim)
    inv_freq = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    ang = np.asarray(pos, dtype=np.float64)[:, None] * inv_freq[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = arr[..., :head_dim // 2], arr[..., head_dim // 2:]
    out = np.empty_like(arr)
    out[..., :head_dim // 2] = x1 * cos - x2 * sin
    out[..., head_dim // 2:] = x2 * cos + x1 * sin
    return out.reshape(-1, n_heads * head_dim)


def ref_llama_forward(params, cfg, ids):
    """独立写一遍 LLaMA 前向（fp64）。"""
    d, H, KVH = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    L, FFN = cfg.num_hidden_layers, cfg.intermediate_size
    hd = d // H
    n_rep = H // KVH
    x = params["model.embed_tokens.weight"][ids].astype(np.float64)
    T = len(ids)
    mask = np.tril(np.ones((T, T)))
    for li in range(L):
        pre = f"model.layers.{li}."
        h = ref_rms_norm(x, params[pre + "input_layernorm.weight"].astype(np.float64),
                         cfg.rms_norm_eps)
        q = h @ params[pre + "self_attn.q_proj.weight"].astype(np.float64).T
        k = h @ params[pre + "self_attn.k_proj.weight"].astype(np.float64).T
        v = h @ params[pre + "self_attn.v_proj.weight"].astype(np.float64).T
        q = ref_rope(q, list(range(T)), H, hd, cfg.rope_theta)
        k = ref_rope(k, list(range(T)), KVH, hd, cfg.rope_theta)
        kt = np.repeat(k.reshape(T, KVH, hd), n_rep, axis=1).reshape(T, H * hd)
        vt = np.repeat(v.reshape(T, KVH, hd), n_rep, axis=1).reshape(T, H * hd)
        scores = np.einsum("thd,mhd->thm", q.reshape(T, H, hd),
                           kt.reshape(T, H, hd)) / math.sqrt(hd)
        # mask 必须显式加头维: (T,m) 与 (T,H,m) 右对齐广播会在 H!=T 时静默错位
        mask3 = mask[:, None, :]
        scores = scores * mask3 - 1e9 * (1 - mask3)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        ctx = np.einsum("thm,mhd->thd", probs, vt.reshape(T, H, hd)).reshape(T, H * hd)
        x = x + ctx @ params[pre + "self_attn.o_proj.weight"].astype(np.float64).T
        h2 = ref_rms_norm(x, params[pre + "post_attention_layernorm.weight"].astype(np.float64),
                          cfg.rms_norm_eps)
        gate = h2 @ params[pre + "mlp.gate_proj.weight"].astype(np.float64).T
        up = h2 @ params[pre + "mlp.up_proj.weight"].astype(np.float64).T
        act = (gate / (1.0 + np.exp(-gate))) * up
        x = x + act @ params[pre + "mlp.down_proj.weight"].astype(np.float64).T
    x = ref_rms_norm(x, params["model.norm.weight"].astype(np.float64), cfg.rms_norm_eps)
    head = params.get("lm_head.weight", params["model.embed_tokens.weight"])
    return x[-1:] @ head.astype(np.float64).T


# --------------------------------------------------------------------------

def make_llama_weights(cfg, seed=0):
    rng = np.random.default_rng(seed)
    d, H, KVH = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    hd = d // H
    w = {
        "model.embed_tokens.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.02),
        "model.norm.weight": np.ones(d),
    }
    for li in range(cfg.num_hidden_layers):
        pre = f"model.layers.{li}."
        w[pre + "input_layernorm.weight"] = np.ones(d)
        w[pre + "post_attention_layernorm.weight"] = np.ones(d)
        w[pre + "self_attn.q_proj.weight"] = rng.standard_normal((H * hd, d)) * 0.05
        w[pre + "self_attn.k_proj.weight"] = rng.standard_normal((KVH * hd, d)) * 0.05
        w[pre + "self_attn.v_proj.weight"] = rng.standard_normal((KVH * hd, d)) * 0.05
        w[pre + "self_attn.o_proj.weight"] = rng.standard_normal((d, H * hd)) * 0.05
        w[pre + "mlp.gate_proj.weight"] = rng.standard_normal((cfg.intermediate_size, d)) * 0.05
        w[pre + "mlp.up_proj.weight"] = rng.standard_normal((cfg.intermediate_size, d)) * 0.05
        w[pre + "mlp.down_proj.weight"] = rng.standard_normal((d, cfg.intermediate_size)) * 0.05
    w["lm_head.weight"] = rng.standard_normal((cfg.vocab_size, d)) * 0.02
    return {k: v.astype(np.float32) for k, v in w.items()}


def small_cfg():
    return llama_mod.LlamaConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        max_position_embeddings=64, rope_theta=10000.0)


def test_safetensors():
    rng = np.random.default_rng(0)
    tensors = {"a": rng.standard_normal((4, 8)).astype(np.float32),
               "b": rng.standard_normal((3,)).astype(np.float32),
               "c": rng.standard_normal((2, 3, 5)).astype(np.float32)}
    st.write_safetensors("t_st.safetensors", tensors, metadata={"format": "pt"})
    back = st.read_all("t_st.safetensors")
    for k in tensors:
        assert np.allclose(back[k], tensors[k]), k
    meta = st.get_metadata("t_st.safetensors")
    assert meta.get("format") == "pt"
    names = st.list_tensors("t_st.safetensors")
    assert names["a"]["shape"] == [4, 8]
    os.remove("t_st.safetensors")
    ok("safetensors 读写", True, "(3 张量 round-trip + metadata)")


def test_llama_numerics():
    cfg = small_cfg()
    w = make_llama_weights(cfg, seed=1)
    ids = [1, 5, 9, 13]
    model = llama_mod.LlamaModel(cfg, {k: v for k, v in w.items()})
    logits, _ = model.forward(ids)
    ref = ref_llama_forward(w, cfg, ids)[0]
    rel = float(np.abs(logits - ref).max() / (np.abs(ref).max() + 1e-12))
    assert rel < 1e-4, f"LLaMA 数值偏差 {rel}"
    ok("LLaMA 数值正确性", True, f"(vs 独立参考实现, rel={rel:.2e})")


def test_convert_and_quantized():
    cfg = small_cfg()
    w = make_llama_weights(cfg, seed=2)
    st.write_safetensors("t_llama.safetensors", w)
    llama_mod.convert_safetensors("t_llama.safetensors", "t_llama.acorn", cfg,
                                  quantize=True, verbose=False)
    model = acorn.load("t_llama.acorn")
    ids = [1, 5, 9, 13]
    logits = model.forward(ids)
    ref = ref_llama_forward(w, cfg, ids)[0]
    rel = float(np.abs(logits - ref).max() / (np.abs(ref).max() + 1e-12))
    # int4 量化损失（~7%）+ 量化模型本身
    assert rel < 0.6, f"量化后偏差过大 {rel}"
    # 常驻内存应为 fp32 的 ~15%
    fp32_bytes = sum(v.nbytes for v in w.values())
    ratio = model.resident_bytes() / fp32_bytes
    assert ratio < 0.25, f"常驻内存未压缩: {ratio}"
    ok("转换器 + 量化 LLaMA", True,
       f"(rel={rel:.3f}, 常驻 {ratio:.1%} of fp32, arch 自动分派 OK)")
    os.remove("t_llama.safetensors")
    os.remove("t_llama.acorn")


def test_kv_cache_consistency():
    cfg = small_cfg()
    w = make_llama_weights(cfg, seed=3)
    model = llama_mod.LlamaModel(cfg, w)
    ids = [2, 4, 6, 8, 10]
    full, _ = model.forward(ids)
    logits, cache = model.forward(ids[:3])
    for nid in ids[3:]:
        logits, cache = model.forward([nid], cache)
    rel = float(np.abs(logits - full).max() / (np.abs(full).max() + 1e-12))
    assert rel < 1e-4, f"KV cache 不一致 {rel}"
    ok("LLaMA KV Cache 一致性", True, f"(增量 == 全前向, rel={rel:.2e})")


def test_rope_styles():
    """interleaved 与 half 语义必须不同 —— 接真模型时暴露的隐患"""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1, 8))
    pos = [3]
    a = ops.rope_apply(x, pos, 8, style="interleaved")
    b = ops.rope_apply(x, pos, 8, style="half")
    d = float(np.abs(a - b).max())
    assert d > 1e-3, "两种 RoPE 语义不应相同"
    # half 语义应与独立参考一致
    ref = ref_rope(x.astype(np.float64), pos, 1, 8)[0]
    rel = float(np.abs(b - ref).max() / (np.abs(ref).max() + 1e-12))
    assert rel < 1e-6, f"half RoPE 与参考不符 {rel}"
    # 往返
    back = ops.rope_apply(a, pos, 8, inverse=True, style="interleaved")
    assert float(np.abs(back - x).max()) < 1e-9
    ok("RoPE 双语义", True, f"(interleaved≠half, half 与参考 rel={rel:.1e})")


def test_tokenizer():
    """构造一个小 BPE tokenizer 并验证 round-trip"""
    # 简单词表: 单字节 + 若干合并词
    from acorn.tokenizer import _BYTE_ENCODER
    vocab = {}
    for b, u in _BYTE_ENCODER.items():
        vocab[u] = len(vocab)
    merges = []
    # 把 "he" "ll" "o" 合并
    for a, b in [("h", "e"), ("l", "l"), ("l", "o")]:
        pair = a + b
        if pair not in vocab:
            vocab[pair] = len(vocab)
        merges.append(f"{a} {b}")
    tok = BPETokenizer(vocab, merges, pattern=r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
    text = "hello world 42!"
    ids = tok.encode(text)
    assert len(ids) > 0
    out = tok.decode(ids)
    assert out == text, f"round-trip 失败: {out!r} != {text!r}"
    # 特殊 token
    tok2 = BPETokenizer(vocab, merges, special_tokens={"<|bos|>": 100})
    ids2 = tok2.encode("a<|bos|>b", allow_special=True)
    assert 100 in ids2
    ok("BPE 分词器", True, f"(round-trip + 特殊 token, {len(ids)} tokens)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.4 自测 (真实模型接入)")
    test_safetensors()
    test_llama_numerics()
    test_convert_and_quantized()
    test_kv_cache_consistency()
    test_rope_styles()
    test_tokenizer()
    print(f"\n全部通过 ({PASS} 项)")
