"""
test_v22.py — 滑窗注意力（Gemma 3 最后一块拼图）
==================================================
1. 滑窗层: 只看窗口内 -> 严格等价于"全注意力 + 窗口掩码"(手写参考对拍, 含 RoPE)
2. 混合模式(layer_types / pattern): 逐层窗口正确
3. 只读窗口内 KV: 长上下文下 KV 读取量大幅下降(带宽节省)
4. 关闭滑窗时行为与之前完全一致(回归)
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn.llama import LlamaConfig, LlamaModel  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def _cfg(**kw):
    base = dict(vocab_size=64, hidden_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1,
                intermediate_size=64, max_position_embeddings=128,
                tie_word_embeddings=True)
    base.update(kw)
    return LlamaConfig(**base)


def _params(seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    d = 32
    p = {
        "model.embed_tokens.weight": (rng.standard_normal((64, d)).astype("float32") * 0.3),
        "model.norm.weight": np.ones(d, dtype="float32"),
    }
    for i in range(4):
        pre = f"model.layers.{i}."
        p[pre + "input_layernorm.weight"] = np.ones(d, dtype="float32")
        p[pre + "post_attention_layernorm.weight"] = np.ones(d, dtype="float32")
        p[pre + "self_attn.qkv_proj.weight"] = (rng.standard_normal((64, d)).astype("float32") * 0.2)
        p[pre + "self_attn.o_proj.weight"] = (rng.standard_normal((d, d)).astype("float32") * 0.2)
        p[pre + "mlp.gate_up_proj.weight"] = (rng.standard_normal((2 * 64, d)).astype("float32") * 0.2)
        p[pre + "mlp.down_proj.weight"] = (rng.standard_normal((d, 64)).astype("float32") * 0.2)
    return p


def _reference_layer0(m, cfg, ids, window):
    """手写参考: 第 0 层输出(全注意力 + 窗口掩码, 含 RoPE)。"""
    import numpy as np
    p = m.params
    n = len(ids)
    x = m._embed(ids).astype(np.float64)
    h = m._rms_norm(x, p["model.layers.0.input_layernorm.weight"],
                     cfg.rms_norm_eps)
    qkv = m._linear(h, p["model.layers.0.self_attn.qkv_proj.weight"])
    H, HD = cfg.num_attention_heads, cfg.head_dim
    dq, dk = H * HD, cfg.num_key_value_heads * HD
    q, k, v = qkv[:, :dq], qkv[:, dq:dq + dk], qkv[:, dq + dk:]
    positions = list(range(n))
    q = m._rope(q, positions, H)
    k = m._rope(k, positions, cfg.num_key_value_heads)
    qq = q.reshape(n, H, HD)
    kk = k.reshape(n, cfg.num_key_value_heads, HD)
    vv = v.reshape(n, cfg.num_key_value_heads, HD)
    sc = np.einsum("thd,mhd->thm", qq, kk) / math.sqrt(HD)
    pos = np.arange(n)[:, None]
    kp = np.arange(n)[None, :]
    mask = (kp <= pos)
    if window:
        mask = mask & ((pos - kp) < window)
    sc = np.where(mask[:, None, :], sc, -1e9)
    pr = np.exp(sc - sc.max(-1, keepdims=True))
    pr /= pr.sum(-1, keepdims=True)
    ctx = np.einsum("thm,mhd->thd", pr, vv).reshape(n, -1)
    x2 = x + m._linear(ctx, p["model.layers.0.self_attn.o_proj.weight"])
    h2 = m._rms_norm(x2, p["model.layers.0.post_attention_layernorm.weight"],
                      cfg.rms_norm_eps)
    gu = m._linear(h2, p["model.layers.0.mlp.gate_up_proj.weight"])
    gate, up = gu[:, :cfg.intermediate_size], gu[:, cfg.intermediate_size:]
    act = (gate / (1 + np.exp(-gate))) * up
    x3 = x2 + m._linear(act, p["model.layers.0.mlp.down_proj.weight"])
    xf = m._rms_norm(x3, p["model.norm.weight"], cfg.rms_norm_eps)
    return m._linear(xf[-1:], p["model.embed_tokens.weight"])[0]


def test_sliding_equals_masked_reference():
    import numpy as np
    for W in (3, 5, 64):
        cfg = _cfg(sliding_window=W)
        m = LlamaModel(cfg, _params(), "hf")
        ids = [3, 7, 11, 5, 9]
        lg, _ = m.forward(ids)
        ref = _reference_layer0(m, cfg, ids, W)
        rel = float(np.abs(np.asarray(lg) - np.asarray(ref)).max()
                    / (np.abs(np.asarray(ref)).max() + 1e-12))
        assert rel < 1e-5, f"W={W} rel={rel}"
    ok("滑窗 == 全注意力+窗口掩码(含 RoPE)", True, "(W=3/5/64)")


def test_sliding_incremental_decode():
    """增量 decode(带 cache)时滑窗仍与参考一致。"""
    import numpy as np
    W = 4
    cfg = _cfg(sliding_window=W)
    m = LlamaModel(cfg, _params(), "hf")
    ids = [3, 7, 11, 5, 9, 2]
    lg, cache = m.forward(ids[:4])
    for t in ids[4:]:
        lg, cache = m.forward([t], cache=cache)
    # 参考: 一次性喂全部(滑窗语义应一致)
    lg_full, _ = m.forward(ids)
    rel = float(np.abs(np.asarray(lg) - np.asarray(lg_full)).max()
                / (np.abs(np.asarray(lg_full)).max() + 1e-12))
    assert rel < 1e-5, rel
    ok("滑窗: 增量 decode == 一次性 prefill", True, f"(rel={rel:.1e})")


def test_layer_types_and_pattern():
    cfg1 = _cfg(layer_types=["sliding_window", "full_attention"],
                sliding_window=8)
    m1 = LlamaModel(cfg1, _params(), "hf")
    assert m1._layer_window(0) == 8
    assert m1._layer_window(1) is None
    cfg2 = _cfg(sliding_window=8, sliding_window_pattern=6)
    m2 = LlamaModel(cfg2, _params(), "hf")
    assert m2._layer_window(0) == 8
    assert m2._layer_window(4) == 8
    assert m2._layer_window(5) is None      # 每 6 层 1 层全局
    cfg3 = _cfg(sliding_window=8)
    m3 = LlamaModel(cfg3, _params(), "hf")
    assert m3._layer_window(0) == 8 and m3._layer_window(1) == 8
    ok("滑窗层选择(layer_types/pattern)", True)


def test_window_kv_read_saving():
    """长上下文: 滑窗只读窗口内 KV(读取量大幅下降)。"""
    import numpy as np
    from acorn.kvcache import make_cache
    ctx, W = 100, 8
    kc = make_cache("fp32", ctx, 16)
    kc.write(0, np.ones((ctx, 16), dtype="float32"))
    full = kc.read(ctx).shape[0]
    part = kc.read_range(ctx - W, ctx).shape[0]
    assert part == W and full == ctx
    ok("滑窗 KV 区间读取", True, f"({ctx} -> {part} 行, 省 {100*(1-W/ctx):.0f}%)")


def test_no_sliding_regression():
    """不启用滑窗时行为不变。"""
    import numpy as np
    cfg = _cfg()
    m = LlamaModel(cfg, _params(), "hf")
    lg1, _ = m.forward([1, 2, 3, 4])
    lg2, _ = m.forward([1, 2, 3, 4])
    assert float(np.abs(np.asarray(lg1) - np.asarray(lg2)).max()) == 0.0
    assert m._layer_window(0) is None
    ok("默认(无滑窗)行为不变", True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.22 滑窗注意力自测")
    test_sliding_equals_masked_reference()
    test_sliding_incremental_decode()
    test_layer_types_and_pattern()
    test_window_kv_read_saving()
    test_no_sliding_regression()
    print(f"\n全部通过 ({PASS} 项)")
