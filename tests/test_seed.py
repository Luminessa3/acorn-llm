"""
test_seed.py — 种子内核自测（零第三方依赖，含 NumPy 不可用场景）
=================================================================
运行: python tests/test_seed.py

覆盖:
  1. autograd 梯度数值对拍（有限差分, 含 weight-tying 双路径梯度累加）
  2. int4 量化 round-trip 误差上界
  3. pack -> load 容器 round-trip
  4. 因果 mask 正确性（上三角概率为 0）
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import _autograd as ag  # noqa: E402
from acorn import _ops as ops  # noqa: E402
from acorn.model import TinyGPT, TinyGPTConfig  # noqa: E402
from acorn.pack import (dequantize_int4, pack_model,  # noqa: E402
                        quantize_int4_channelwise)

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_gradient_check():
    """有限差分 vs autograd。"""
    rng = random.Random(3)
    m = TinyGPT(TinyGPTConfig(vocab_size=9, d_model=8, n_layers=1, n_heads=2, ctx=6), seed=3)
    idx = [1, 3, 5, 2, 7]
    targets = [3, 5, 2, 7, 1]

    def fwd_loss():
        out = m.loss(idx, targets)
        return float(out.data if isinstance(out, ag.Node) else out)

    loss = m.loss(idx, targets)
    ag.backward(loss)

    h = 1e-6
    checked = 0

    def _get(data, spot):
        v = data[spot[0]]
        return v if len(spot) == 1 else v[spot[1]]

    def _set(data, spot, val):
        if len(spot) == 1:
            data[spot[0]] = val
        else:
            data[spot[0]][spot[1]] = val

    for name in ["w_emb", "wq_0_0", "wk_0_1", "wv_0_0", "wo_0", "w1_0", "b1_0", "w2_0",
                 "b2_0", "ln1_0", "ln_f"]:
        node = m.params[name]
        data, grad = node.data, node.grad
        is_1d = not hasattr(data[0], "__len__")
        spots = [(i,) for i in range(len(data))] if is_1d else \
            [(i, j) for i in range(len(data)) for j in range(len(data[0]))]
        rng.shuffle(spots)
        for spot in spots[:4]:
            orig = _get(data, spot)
            _set(data, spot, orig + h)
            lp = fwd_loss()
            _set(data, spot, orig - h)
            lm = fwd_loss()
            _set(data, spot, orig)
            num = (lp - lm) / (2 * h)
            ana = _get(grad, spot)
            denom = max(1.0, abs(num), abs(ana))
            assert abs(num - ana) / denom < 2e-3, (
                f"{name}{spot} 数值梯度 {num:.6f} vs autograd {ana:.6f}")
            checked += 1
    ok("梯度对拍(有限差分)", True, f"({checked} 个位置, 含 weight-tying 双路径累加)")


def test_int4_roundtrip():
    rng = random.Random(5)
    n, mm = 17, 9  # 奇数尺寸，验证 nibble padding
    w = [[rng.uniform(-1, 1) for _ in range(mm)] for _ in range(n)]
    packed, scales = quantize_int4_channelwise(w)
    w2 = dequantize_int4(packed, scales, (n, mm))
    # 误差上界: 每通道 scale/2 (round 量化) + 7/7 伸缩 => <= max_j(s_j)/2
    worst = max(abs(w[i][j] - w2[i][j]) for i in range(n) for j in range(mm))
    bound = max(scales) / 2 + 1e-9
    ok("int4 round-trip", worst <= bound, f"(最大误差 {worst:.5f} <= 界 {bound:.5f})")
    ok("int4 压缩率", len(packed) <= math.ceil(n * mm / 2), "(0.5B/参数)")


def test_pack_load_roundtrip():
    # 15 步：让模型脱离"均匀 logits"区，top-1 指标才有意义
    model = acorn.train(steps=15, verbose=False)
    stats = pack_model(model, "test_tmp.acorn", verbose=False)
    loaded = acorn.load("test_tmp.acorn")

    ids = model.encode("Acorn: ")
    l1 = model.forward(ids)
    l1 = l1.data if isinstance(l1, ag.Node) else l1
    l2 = loaded.forward(ids)
    if ops.HAS_NUMPY:
        diff = float(abs(l1 - l2).mean())
        top1_agree = float((l1.argmax(axis=1) == l2.argmax(axis=1)).mean())
    else:
        diff = sum(abs(a - b) for ra, rb in zip(l1, l2) for a, b in zip(ra, rb))
        diff /= sum(len(r) for r in l1)
        top1_agree = sum(
            1 for ra, rb in zip(l1, l2)
            if ra.index(max(ra)) == rb.index(max(rb))) / len(l1)
    # int4 理论相对误差 ~1/14=7%，多层累积后 logits 平均差在该量级属预期
    ok("pack->load round-trip", diff < 0.4, f"(logits 平均差 {diff:.4f})")
    ok("量化后 top-1 预测一致率", top1_agree >= 0.75, f"({top1_agree:.0%})")
    ok("容器压缩比 >= 6x", stats["ratio"] >= 6.0, f"({stats['ratio']:.2f}x)")
    os.remove("test_tmp.acorn")


def test_causal_mask():
    s = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    p = ops.softmax_rows(ops.causal_mask(s))
    for i in range(3):
        for j in range(i + 1, 3):
            assert p[i][j] < 1e-8, f"上三角泄漏: p[{i}][{j}]={p[i][j]}"
    ok("因果 mask", True, "(上三角概率≈0)")
    # 生成不偷看未来: 用乱序 targets 训练一步 loss 应等于逐位交叉熵
    m = TinyGPT(TinyGPTConfig(vocab_size=5, d_model=4, n_layers=1, n_heads=1, ctx=4), seed=1)
    ids, tg = [0, 1, 2, 3], [1, 2, 3, 4]
    logits = m.forward(ids)
    logits = logits.data if hasattr(logits, "data") else logits
    if ops.HAS_NUMPY:
        import numpy as np
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        ref = -sum(math.log(float(probs[i, t]) + 1e-12) for i, t in enumerate(tg)) / 4
    else:
        ref = None
    if ref is not None:
        got = m.loss(ids, tg)
        got = float(got.data if hasattr(got, "data") else got)
        assert abs(got - ref) < 1e-9, f"{got} vs {ref}"
        ok("交叉熵与手算一致", True, f"({got:.6f})")


def test_train_loss_decreases():
    m = acorn.train(steps=12, verbose=False)
    # 用语料内片段评估（学过的分布），loss 应显著低于均匀基线 ln(V)
    seq = m.encode("The acorn framework ")
    out = m.loss(seq[:-1], seq[1:])
    l0 = float(out.data if hasattr(out, "data") else out)
    ok("训练有效(loss 低于均匀基线)", l0 < math.log(m.config.vocab_size),
       f"(语料片段 loss={l0:.3f} < ln(V)={math.log(m.config.vocab_size):.3f})")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} 种子自测 | 内核后端: "
          f"{'numpy' if ops.HAS_NUMPY else 'pure-python'}")
    test_gradient_check()
    test_int4_roundtrip()
    test_pack_load_roundtrip()
    test_causal_mask()
    test_train_loss_decreases()
    print(f"\n全部通过 ({PASS} 项)")
