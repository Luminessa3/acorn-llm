"""
test_v07.py — 层流式加载自测
=============================
  1. 流式 vs 全量: 输出必须一致（数值）
  2. 常驻内存: 流式 << 全量（兑现"更小空间"）
  3. 层释放: 换层后旧层被驱逐
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import llama as llama_mod  # noqa: E402
from acorn import safetensors as st  # noqa: E402
from acorn.stream import LayerStore  # noqa: E402

import numpy as np  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def build_and_convert(path, seed=33):
    cfg = llama_mod.LlamaConfig(
        vocab_size=48, hidden_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        max_position_embeddings=64)
    rng = np.random.default_rng(seed)
    d, H, KVH = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    hd = d // H
    w = {
        "model.embed_tokens.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.02),
        "model.norm.weight": np.ones(d),
        "lm_head.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.02),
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
    w = {k: v.astype(np.float32) for k, v in w.items()}
    src = path + ".safetensors"
    st.write_safetensors(src, w)
    llama_mod.convert_safetensors(src, path, cfg, quantize=True, verbose=False)
    os.remove(src)
    return cfg


def test_streaming_matches_full():
    path = "t_stream.acorn"
    cfg = build_and_convert(path)
    ids = [1, 5, 9, 13, 17]

    full = acorn.load(path)
    lg_full = np.asarray(full.forward(ids))

    sm = acorn.runtime.load_streaming(path, max_resident_layers=1)
    lg_stream = np.asarray(sm.forward(ids))

    diff = float(np.abs(lg_full - lg_stream).max() /
                 (np.abs(lg_full).max() + 1e-12))
    assert diff < 1e-6, f"流式与全量不一致: {diff}"
    ok("流式 vs 全量数值一致", True, f"(diff={diff:.2e})")

    # 常驻内存对比
    st_full = full.resident_bytes()
    st_stream = sm._llama.store.stats()["resident_bytes"]
    assert st_stream < st_full * 0.6, f"常驻未显著降低: {st_stream} vs {st_full}"
    ok("流式常驻内存", True,
       f"({st_full/1024:.0f}KB -> {st_stream/1024:.0f}KB, "
       f"省 {st_full/max(st_stream,1):.1f}x)")

    # 层释放: 遍历所有层后常驻不应累积
    for li in range(cfg.num_hidden_layers):
        sm._llama.forward([1])
    stats = sm._llama.store.stats()
    assert stats["resident"] <= stats["max_resident"] + 4, \
        f"层未及时释放: {stats}"
    ok("层驱逐(LRU)", True, f"(常驻张量 {stats['resident']} 个)")
    sm._llama.store.close()
    os.remove(path)


def test_store_direct():
    path = "t_stream2.acorn"
    cfg = build_and_convert(path, seed=44)
    store = LayerStore(path)
    assert len(store.layer_names()) > 1
    layer = store.get_layer("model.layers.0")
    assert len(layer) > 0
    b = store.stats()
    assert b["resident_bytes"] > 0
    store.close()
    os.remove(path)
    ok("LayerStore 直接使用", True, f"({len(store.layer_names())} 个层组)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.7 层流式自测")
    test_streaming_matches_full()
    test_store_direct()
    print(f"\n全部通过 ({PASS} 项)")
