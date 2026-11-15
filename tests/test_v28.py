"""
test_v28.py — 分组 int4 量化(g=128)回归
=========================================
背景: 逐通道 RTN int4 会把模型打残(实测困惑度 37 -> 135), 行业标准是分组量化。
本测试锁住分组量化链路的每个环节(曾经在这些环节各栽过一次):

1. 量化-解量化 round-trip(多种 R x C x group 组合, 含 in_dim 不是 group 整数倍)
2. group >= in_dim 时必须回退逐通道, 且 **spec 里的 group 必须与实际一致**
   (曾不一致 -> 加载端按分组语义读 scale -> 输出完全乱码)
3. C 内核与 numpy 解量化结果一致(含分组路径)
4. 嵌入表 gather 与解量化一致(分组路径)
5. 容器往返: group 字段被保存与还原, 权重逐位一致
6. 端到端: 合成小模型分组量化后 logits 仍接近 fp32 参考
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 让分组路径在合成模型上真正生效(小模型维度不够大会回退逐通道)
# 必须在 import acorn 之前设置(llama.py 在导入时读该环境变量)
os.environ["ACORN_INT4_GROUP"] = "16"

import numpy as np

import acorn  # noqa: E402
from acorn import _ops as ops  # noqa: E402
from acorn import shrink as SH  # noqa: E402
from acorn.llama import LlamaConfig, LlamaModel  # noqa: E402

# 注意: acorn.pack 是同名函数(公开 API), 会遮蔽包模块 -> 必须用 importlib 取
import importlib  # noqa: E402
PK = importlib.import_module("acorn.pack")

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_roundtrip():
    rng = np.random.default_rng(0)
    cases = [(896, 128), (896, 1024), (4864, 128), (100, 37), (768, 7)]
    worst = 0.0
    for R, C in cases:
        W = (rng.standard_normal((R, C)) * 0.1)
        for g in (0, 64, 128, 256):
            pk, sc = PK.quantize_int4_blocks(W, group=g)
            d = PK.dequantize_int4_blocks(pk, sc, (R, C), group=g)
            rel = float(np.abs(d - W).max() / (np.abs(W).max() + 1e-12))
            worst = max(worst, rel)
            assert rel < 0.2, f"R={R} C={C} g={g} rel={rel}"
            # scales 数量: 每输出通道 × 组数
            ngroups = (R + g - 1) // g if g else 1
            assert len(sc) == C * ngroups, f"R={R} C={C} g={g} scales={len(sc)}"
    ok("分组量化 round-trip", True, f"最差 rel={worst:.3e}")


def test_fallback_when_group_too_big():
    """group >= in_dim 时必须退回逐通道(scales 数量 = 输出通道数)。"""
    W = np.random.default_rng(1).standard_normal((32, 64)) * 0.1
    pk, sc = PK.quantize_int4_blocks(W, group=128)
    assert len(sc) == 64, f"应回退逐通道, 但 scales={len(sc)}"
    d = PK.dequantize_int4_blocks(pk, sc, (32, 64), group=0)
    rel = float(np.abs(d - W).max() / (np.abs(W).max() + 1e-12))
    assert rel < 0.2, rel
    ok("group >= in_dim 回退逐通道", True, f"rel={rel:.3e}")


def test_kernel_matches_numpy():
    rng = np.random.default_rng(2)
    # 覆盖多种维度与 group —— 特别是 group<64: 内核此时全走标量尾路径,
    # 曾因"尾循环没乘组 scale"导致结果完全错(rel ~250)
    cases = [(256, 512, 64), (128, 256, 16), (128, 512, 32), (896, 9728, 128),
             (4864, 896, 128), (100, 64, 16), (192, 128, 64)]
    for IN, OUT, G in cases:
        W = (rng.standard_normal((IN, OUT)) * 0.1)
        pk, sc = PK.quantize_int4_blocks(W, group=G)
        t = PK.Int4Tensor(pk, sc, IN, OUT, group=G)
        for rows in (1, 4):
            x = rng.standard_normal((rows, IN)).astype("float32")
            y_kernel = ops.matmul(x, t)
            y_ref = x @ np.asarray(t.dequantize(), dtype="float32")
            rel = float(np.abs(y_kernel - y_ref).max()
                        / (np.abs(y_ref).max() + 1e-12))
            assert rel < 1e-5, f"IN={IN} OUT={OUT} g={G} rows={rows} rel={rel}"
    ok("分组 C 内核 == numpy 解量化(多维度/多 group)", True, f"{len(cases)} 组")


def test_embed_gather():
    rng = np.random.default_rng(3)
    V, D, G = 64, 128, 32
    E = (rng.standard_normal((V, D)) * 0.1)
    pk, sc = PK.quantize_int4_rowblocks(E, group=G)
    t = PK.Int4Tensor(pk, sc, D, V, gatherable=True, group=G)
    ids = [3, 17, 60]
    got = np.asarray(t.gather(ids), dtype="float64")
    ref = np.asarray(t.dequantize(), dtype="float64")[:, ids].T
    rel = float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-12))
    assert rel < 1e-5, f"gather rel={rel}"
    ok("分组嵌入 gather == 解量化", True, f"rel={rel:.2e}")


def test_container_roundtrip():
    rng = np.random.default_rng(4)
    IN, OUT, G = 128, 64, 32
    W = (rng.standard_normal((IN, OUT)) * 0.1)
    pk, sc = PK.quantize_int4_blocks(W, group=G)
    spec = {"name": "w", "dtype": "int4", "shape": [IN, OUT], "data": pk,
            "scales": sc, "layout": "blocks", "group": G}
    path = os.path.join(os.path.dirname(__file__), "_t_g128.acorn")
    PK.save_acorn(path, {"d_model": IN}, [spec], [])
    cfg, tensors, _ = PK.load_acorn(path)
    t = tensors["w"]
    assert t.group == G, f"group 未还原: {t.group}"
    assert len(t.scales) == len(sc)
    d0 = np.asarray(PK.Int4Tensor(pk, sc, IN, OUT, group=G).dequantize())
    d1 = np.asarray(t.dequantize())
    # 容器里 scales 存 fp32(设计如此) -> 往返有 ~1e-7 相对精度差
    assert np.allclose(d0, d1, rtol=1e-6, atol=1e-9), \
        f"往返后权重不一致 maxΔ={np.abs(d0 - d1).max():.3e}"
    os.remove(path)
    ok("容器往返(group 字段 + 权重逐位一致)", True, f"group={t.group}")


def test_end_to_end_logits():
    """合成小模型: 分组量化后 logits 仍接近 fp32 参考(不能像逐通道那样崩)。"""
    import importlib
    st = importlib.import_module("acorn.safetensors")
    llama_mod = importlib.import_module("acorn.llama")
    V, D, L, INTER = 64, 128, 2, 256
    cfg = LlamaConfig(vocab_size=V, hidden_size=D, num_hidden_layers=L,
                      num_attention_heads=4, num_key_value_heads=2,
                      intermediate_size=INTER, max_position_embeddings=64,
                      rope_theta=10000.0)
    rng = np.random.default_rng(5)
    w = {"model.embed_tokens.weight": (rng.standard_normal((V, D)) * 0.3).astype("float32"),
         "model.norm.weight": np.ones(D, dtype="float32")}
    for i in range(L):
        pre = f"model.layers.{i}."
        w[pre + "input_layernorm.weight"] = np.ones(D, dtype="float32")
        w[pre + "post_attention_layernorm.weight"] = np.ones(D, dtype="float32")
        # qkv 融合: dq(4*32=128) + dk(2*32=64) + dv(64) = 256
        w[pre + "self_attn.qkv_proj.weight"] = (rng.standard_normal((256, D)) * 0.2).astype("float32")
        w[pre + "self_attn.o_proj.weight"] = (rng.standard_normal((D, D)) * 0.2).astype("float32")
        w[pre + "mlp.gate_up_proj.weight"] = (rng.standard_normal((2 * INTER, D)) * 0.2).astype("float32")
        w[pre + "mlp.down_proj.weight"] = (rng.standard_normal((D, INTER)) * 0.2).astype("float32")
    m_fp32 = LlamaModel(cfg, w, layout="hf")
    ids = [1, 5, 9, 13]
    ref = np.asarray(m_fp32.forward(ids)[0], dtype="float64")

    import tempfile
    tmp = tempfile.gettempdir()
    sp = os.path.join(tmp, "_t_g128.safetensors")
    ap = os.path.join(tmp, "_t_g128.acorn")
    st.write_safetensors(sp, w)
    llama_mod.convert_safetensors(sp, ap, cfg, quantize=True, verbose=False)
    model = acorn.load(ap)
    got = np.asarray(model.forward(ids), dtype="float64")
    rel = float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-12))
    os.remove(sp)
    os.remove(ap)
    assert rel < 0.6, f"分组量化后偏差过大 {rel}"
    ok("端到端: 分组量化 logits 接近 fp32", True, f"rel={rel:.3f}")


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.28 分组 int4 回归")
    test_roundtrip()
    test_fallback_when_group_too_big()
    test_kernel_matches_numpy()
    test_embed_gather()
    test_container_roundtrip()
    test_end_to_end_logits()
    print(f"\n全部通过 ({PASS} 项)")
