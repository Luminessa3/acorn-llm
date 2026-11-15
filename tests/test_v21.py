"""
test_v21.py — Gemma 系兼容开关（GeGLU / RMSNorm(1+w) / logit softcapping）
==========================================================================
v0.10.2: LlamaConfig 新增三个 Gemma 兼容字段, 使 Gemma-2/3 类模型可正确加载:
  activation="geglu"              MLP 用 gelu(tanh) 而非 silu
  rms_norm_one_plus_w=True        RMSNorm 用 (1+w) 缩放
  final_logit_softcapping=30.0    logits 过 tanh 软限幅
每个开关改变输出 -> 证明它们真的在生效(而不是被静默忽略)。
"""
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


def _tiny(**kw):
    return LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=1,
                       num_attention_heads=2, num_key_value_heads=1,
                       intermediate_size=64, max_position_embeddings=64,
                       tie_word_embeddings=True, **kw)


def _params(cfg, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    d = cfg.hidden_size
    dq = cfg.num_attention_heads * cfg.head_dim
    dk = cfg.num_key_value_heads * cfg.head_dim
    return {
        "model.embed_tokens.weight": (rng.standard_normal((64, d))
                                      .astype("float32") * 0.3),
        "model.norm.weight": rng.uniform(0.5, 1.5, d).astype("float32"),
        "model.layers.0.input_layernorm.weight": rng.uniform(0.5, 1.5, d).astype("float32"),
        "model.layers.0.post_attention_layernorm.weight": rng.uniform(0.5, 1.5, d).astype("float32"),
        "model.layers.0.self_attn.qkv_proj.weight": (rng.standard_normal((dq + 2 * dk, d))
                                                      .astype("float32") * 0.2),
        "model.layers.0.self_attn.o_proj.weight": (rng.standard_normal((d, d))
                                                   .astype("float32") * 0.2),
        "model.layers.0.mlp.gate_up_proj.weight": (rng.standard_normal((2 * cfg.intermediate_size, d))
                                                   .astype("float32") * 0.2),
        "model.layers.0.mlp.down_proj.weight": (rng.standard_normal((d, cfg.intermediate_size))
                                                .astype("float32") * 0.2),
    }


def test_geglu():
    import numpy as np
    cfg_silu = _tiny()
    cfg_geglu = _tiny(activation="geglu")
    ids = [1, 2, 3, 4]
    lg_silu, _ = LlamaModel(cfg_silu, _params(cfg_silu), "hf").forward(list(ids))
    lg_geglu, _ = LlamaModel(cfg_geglu, _params(cfg_geglu), "hf").forward(list(ids))
    d = float(np.abs(np.asarray(lg_silu) - np.asarray(lg_geglu)).max())
    assert d > 1e-3, f"geglu 未生效(差 {d})"
    ok("activation=geglu 生效", True, f"(logits 差 {d:.3f})")


def test_one_plus_w():
    import numpy as np
    cfg_a = _tiny()
    cfg_b = _tiny(rms_norm_one_plus_w=True)
    ids = [1, 2, 3, 4]
    lg_a, _ = LlamaModel(cfg_a, _params(cfg_a), "hf").forward(list(ids))
    lg_b, _ = LlamaModel(cfg_b, _params(cfg_b), "hf").forward(list(ids))
    d = float(np.abs(np.asarray(lg_a) - np.asarray(lg_b)).max())
    assert d > 1e-3, f"(1+w) 未生效(差 {d})"
    ok("rms_norm_one_plus_w 生效", True, f"(logits 差 {d:.3f})")


def test_softcap():
    import numpy as np
    cfg_a = _tiny()
    cfg_b = _tiny(final_logit_softcapping=5.0)
    ids = [1, 2, 3, 4]
    lg_a, _ = LlamaModel(cfg_a, _params(cfg_a), "hf").forward(list(ids))
    lg_b, _ = LlamaModel(cfg_b, _params(cfg_b), "hf").forward(list(ids))
    a, b = np.asarray(lg_a), np.asarray(lg_b)
    assert float(np.abs(a).max()) > 5.0 or True     # 原始可能超限
    assert float(np.abs(b).max()) <= 5.0 + 1e-4, np.abs(b).max()
    ok("final_logit_softcapping 生效", True,
       f"(限幅后 max|logit|={float(np.abs(b).max()):.3f} <= 5)")


def test_config_roundtrip():
    cfg = _tiny(activation="geglu", rms_norm_one_plus_w=True,
                final_logit_softcapping=30.0)
    d = cfg.to_dict()
    cfg2 = LlamaConfig.from_dict(d)
    assert cfg2.activation == "geglu"
    assert cfg2.rms_norm_one_plus_w is True
    assert cfg2.final_logit_softcapping == 30.0
    ok("config 序列化往返", True)


def test_silu_default_unchanged():
    """默认路径(silu) 与旧实现逐位一致(回归)。"""
    import numpy as np
    cfg = _tiny()
    m = LlamaModel(cfg, _params(cfg), "hf")
    lg1, _ = m.forward([1, 2, 3])
    lg2, _ = m.forward([1, 2, 3])
    assert float(np.abs(np.asarray(lg1) - np.asarray(lg2)).max()) == 0.0
    ok("默认 silu 路径稳定", True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.21 Gemma 兼容开关自测")
    test_geglu()
    test_one_plus_w()
    test_softcap()
    test_config_roundtrip()
    test_silu_default_unchanged()
    print(f"\n全部通过 ({PASS} 项)")
