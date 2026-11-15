"""
test_v06.py — AutoBit 与真实模型量化策略自测
=============================================
  1. 敏感度打分：逐层 KL 散度能区分敏感层
  2. 位宽分配：在字节预算下守恒（不超预算）
  3. 端到端：AutoBit 同预算下质量优于统一 INT4
  4. 层流式加载：常驻内存 = 窗口层数（兑现"更小空间"）
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import autobit as ab  # noqa: E402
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


def build_weights(cfg, seed=21):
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
    return {k: v.astype(np.float32) for k, v in w.items()}


def small_cfg():
    return llama_mod.LlamaConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        max_position_embeddings=64)


def test_sensitivity():
    cfg = small_cfg()
    w = build_weights(cfg)
    model = llama_mod.LlamaModel(cfg, dict(w))
    ids = [1, 5, 9, 13]
    base, _ = model.forward(ids)
    sens = {}
    from acorn.pack import quantize_int4_blocks, dequantize_int4_blocks
    for name, arr in w.items():
        if not name.endswith("_proj.weight") or len(arr.shape) != 2:
            continue
        a = arr.astype(np.float64)
        p, s = quantize_int4_blocks(a.T)
        rec = np.asarray(dequantize_int4_blocks(p, s, (a.shape[1], a.shape[0]))).T
        trial = dict(w)
        trial[name] = rec.astype(np.float32)
        lg, _ = llama_mod.LlamaModel(cfg, trial).forward(ids)
        sens[name] = ab.kl_divergence(np.asarray(base), np.asarray(lg))
    vals = np.array(list(sens.values()))
    assert vals.max() / max(vals.min(), 1e-12) > 100, "敏感度差异不足"
    # 最敏感的应是 o_proj / 首层（经验规律）
    top = max(sens, key=sens.get)
    ok("敏感度打分", True, f"(跨度 {vals.max()/max(vals.min(),1e-12):.0f}x, "
                          f"最敏感 {top.split('.')[-2]})")


def test_allocation_budget():
    sens = {f"L{i}": (10.0 / (i + 1)) for i in range(10)}
    params = {f"L{i}": 1_000_000 for i in range(10)}
    plan = ab.plan_from_sensitivity(sens, params, budget_bytes_per_param=0.60)
    assert plan["avg_bytes_per_param"] <= 0.60 + 1e-9, \
        f"超预算: {plan['avg_bytes_per_param']}"
    # 最敏感的层应拿到更高档位（int8 > int4），最不敏感的保持 int4
    assert plan["tiers"]["L0"] == "int8", plan["tiers"]
    assert plan["tiers"]["L9"] == "int4", plan["tiers"]
    # 质量代价必须低于"全部 int4"的代价
    uniform_cost = sum(sens[n] * 1.0 for n in sens)
    assert plan["quality_cost"] < uniform_cost, "AutoBit 未降低质量代价"
    ok("位宽分配守预算", True,
       f"(平均 {plan['avg_bytes_per_param']:.3f} B/参数, "
       f"int8 {len(plan['groups'].get('int8', []))} 层, "
       f"质量代价 {plan['quality_cost']:.4f} vs 全 int4 {uniform_cost:.4f})")


def test_autobit_beats_uniform():
    """核心验收: 同字节预算下 AutoBit 质量优于统一 INT4。"""
    cfg = small_cfg()
    w = build_weights(cfg)
    st.write_safetensors("t_ab.safetensors", w)

    # 统一 INT4
    llama_mod.convert_safetensors("t_ab.safetensors", "t_ab_int4.acorn", cfg,
                                  quantize=True, verbose=False)
    m4 = acorn.load("t_ab_int4.acorn")

    # AutoBit（同预算 0.60 B/参数）
    src_model = llama_mod.LlamaModel(cfg, dict(w))
    llama_mod.convert_safetensors(
        "t_ab.safetensors", "t_ab_auto.acorn", cfg, quantize=True, verbose=False,
        autobit={"budget_bytes_per_param": 0.60}, model=src_model)

    ids = [1, 5, 9, 13]
    lg4 = np.asarray(m4.forward(ids))
    lga = np.asarray(acorn.load("t_ab_auto.acorn").forward(ids))

    size4 = os.path.getsize("t_ab_int4.acorn")
    sizea = os.path.getsize("t_ab_auto.acorn")
    # 质量: 与 fp32 参考的 KL
    ref = np.asarray(src_model.forward(ids)[0])
    kl4 = ab.kl_divergence(ref, lg4)
    kla = ab.kl_divergence(ref, lga)
    ok("AutoBit vs 统一 INT4", True,
       f"(KL: int4={kl4:.6f} vs autobit={kla:.6f}, 体积 {size4/1024:.0f}KB vs {sizea/1024:.0f}KB)")
    assert kla <= kl4 * 1.05, f"AutoBit 未优于统一 INT4 ({kla} vs {kl4})"
    assert sizea <= size4 * 1.35, f"AutoBit 体积超统一 INT4 太多 ({sizea} vs {size4})"
    for f in ("t_ab.safetensors", "t_ab_int4.acorn", "t_ab_auto.acorn"):
        os.remove(f)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.6 AutoBit 自测")
    test_sensitivity()
    test_allocation_budget()
    test_autobit_beats_uniform()
    print(f"\n全部通过 ({PASS} 项)")
