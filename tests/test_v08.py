"""
test_v08.py — KV Cache int8 自测
=================================
  1. int8 缓存 vs fp32 缓存: 输出一致（量化容差内）
  2. 内存: int8 ≈ fp32 的 25%
  3. 生成路径可用
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import llama as llama_mod  # noqa: E402
from acorn import safetensors as st  # noqa: E402
from acorn.kvcache import Fp32Cache, Int8RowCache, make_cache  # noqa: E402

import numpy as np  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def build(path, seed=55):
    cfg = llama_mod.LlamaConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        max_position_embeddings=128)
    rng = np.random.default_rng(seed)
    d, H, KVH = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    hd = d // H
    w = {"model.embed_tokens.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.02),
         "model.norm.weight": np.ones(d)}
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
    w = {k: v.astype(np.float32) for k, v in w.items()}
    st.write_safetensors(path + ".st", w)
    llama_mod.convert_safetensors(path + ".st", path, cfg, quantize=True, verbose=False)
    os.remove(path + ".st")
    return cfg


def test_int8_consistency():
    path = "t_kv.acorn"
    cfg = build(path)
    ids = [1, 5, 9, 13, 17, 21]
    m_fp = acorn.load(path, kv_cache_kind="fp32")
    m_i8 = acorn.load(path, kv_cache_kind="int8")

    # 全前向（一次 prefill）对比
    lg_fp = np.asarray(m_fp.forward(ids))
    lg_i8 = np.asarray(m_i8.forward(ids))
    rel = float(np.abs(lg_fp - lg_i8).max() / (np.abs(lg_fp).max() + 1e-12))
    assert rel < 0.05, f"int8 缓存偏差过大: {rel}"

    # 增量 decode 对比
    _, c_fp = m_fp._llama.forward(ids)
    _, c_i8 = m_i8._llama.forward(ids)
    for t in range(4):
        l_fp, c_fp = m_fp._llama.forward([t + 2], cache=c_fp)
        l_i8, c_i8 = m_i8._llama.forward([t + 2], cache=c_i8)
    rel2 = float(np.abs(l_fp - l_i8).max() / (np.abs(l_fp).max() + 1e-12))
    assert rel2 < 0.05, f"int8 增量偏差过大: {rel2}"
    ok("int8 KV 一致性", True, f"(prefill rel={rel:.4f}, decode rel={rel2:.4f})")

    # 内存
    bytes_fp = sum(c.nbytes() for c in c_fp["k"].values()) + \
        sum(c.nbytes() for c in c_fp["v"].values())
    bytes_i8 = sum(c.nbytes() for c in c_i8["k"].values()) + \
        sum(c.nbytes() for c in c_i8["v"].values())
    ratio = bytes_i8 / bytes_fp
    assert ratio < 0.30, f"int8 未省内存: {ratio}"
    ok("int8 KV 内存", True, f"(fp32 {bytes_fp}B -> int8 {bytes_i8}B = {ratio:.0%})")
    os.remove(path)


def test_cache_unit():
    c = make_cache("int8", 1024, 64)
    rng = np.random.default_rng(0)
    k = rng.standard_normal((8, 64)).astype("float32")
    c.write(0, k)
    back = c.read(8)
    err = float(np.abs(back - k).max() / (np.abs(k).max() + 1e-12))
    assert err < 0.02, f"单元往返误差 {err}"
    assert c.nbytes() < Fp32Cache(1024, 64).nbytes() * 0.30
    ok("Int8RowCache 单元", True, f"(往返 rel={err:.4f}, 内存 "
                                  f"{c.nbytes()/Fp32Cache(1024,64).nbytes():.0%})")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.8 KV int8 自测")
    test_cache_unit()
    test_int8_consistency()
    print(f"\n全部通过 ({PASS} 项)")
