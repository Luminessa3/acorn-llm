"""
test_v10.py — 结构化剪枝 + 稀疏内核自测
=========================================
  1. 稀疏内核数值正确性: 稀疏结果 == 稠密结果（存活通道一致, 零通道为 0）
  2. FFN 剪枝质量: TinyGPT 剪 25% 后 loss 退化可控
  3. 稀疏加速: 跳过零通道带来实际吞吐提升
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import _kernels as K  # noqa: E402
from acorn import _autograd as ag  # noqa: E402
from acorn.pack import (Int4Tensor, quantize_int4_blocks,  # noqa: E402
                        dequantize_int4_blocks)
from acorn.prune import (bitmap_to_bytes, bitmap_from_bytes,  # noqa: E402
                         compress_channels, prune_ffn)

import numpy as np  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_sparse_kernel_math():
    rng = np.random.default_rng(0)
    R, C = 512, 1024
    W = rng.standard_normal((R, C)) * 0.02
    x = rng.standard_normal((1, R)).astype(np.float32)
    packed, scales = quantize_int4_blocks(W)
    dense = K.gemm_i4_f32(packed, scales, x, R, C, 1)

    # 模拟剪枝: 保留后 50% 通道（按列范数）
    keep = np.zeros(C, dtype=bool)
    keep[np.argsort(np.abs(W).max(axis=0))[::-1][:C // 2]] = True
    comp, cscales = compress_channels(packed, scales, keep)
    idx = [i for i in range(C) if keep[i]]
    sparse = K.gemm_i4_f32_sparse(comp, cscales, idx, x, R, C, 1)

    # 稠密结果中被剪通道置零后应与稀疏一致
    ref = dense.copy()
    ref[:, ~keep] = 0
    diff = float(np.abs(ref - sparse).max() / (np.abs(ref).max() + 1e-12))
    assert diff < 1e-6, f"稀疏内核不一致: {diff}"
    # 位图 round-trip
    assert np.array_equal(bitmap_from_bytes(bitmap_to_bytes(keep), C), keep)
    ok("稀疏内核正确性", True, f"(diff={diff:.1e}, 位图 round-trip ✓)")


def test_prune_quality():
    """TinyGPT: 剪 25% FFN 神经元 -> loss 退化应 < 3x"""
    model = acorn.train(steps=30, verbose=False)

    def corpus_loss():
        seq = model.encode("The acorn framework runs giants in your pocket. ")
        out = model.loss(seq[:-1], seq[1:])
        return float(out.data if isinstance(out, ag.Node) else out)

    base = corpus_loss()

    # 剪枝（HF 布局的 fp 权重上操作, TinyGPT 的 w1/w2 是 (in,out)）
    import copy
    params = model.params
    bitmaps = {}
    for l in range(model.config.n_layers):
        g = params[f"w1_{l}"].data      # (d, fd) 输出通道=列
        d = params[f"w2_{l}"].data      # (fd, d) 输入通道=行
        score = np.linalg.norm(g, axis=0) + \
            np.linalg.norm(params[f"w1_{l}"].data, axis=0)  # 简化: 用 w1 幅度
        n = len(score)
        k = max(1, int(n * 0.75))
        keep = np.zeros(n, dtype=bool)
        keep[np.argsort(score)[::-1][:k]] = True
        g[:, ~keep] = 0
        d[~keep, :] = 0
        bitmaps[l] = keep

    pruned = corpus_loss()
    ratio = pruned / max(base, 1e-9)
    assert ratio < 3.0, f"剪枝后 loss 退化过大: {base:.3f} -> {pruned:.3f} ({ratio:.1f}x)"
    ok("FFN 剪枝质量(25%)", True,
       f"(loss {base:.4f} -> {pruned:.4f} = {ratio:.2f}x)")


def test_sparse_speed():
    if not K.available():
        print("  [skip] 无原生内核")
        return
    rng = np.random.default_rng(1)
    R, C = 4096, 11008
    W = rng.standard_normal((R, C)) * 0.02
    x = rng.standard_normal((1, R)).astype(np.float32)
    packed, scales = quantize_int4_blocks(W)

    keep = np.zeros(C, dtype=bool)
    keep[rng.choice(C, C // 2, replace=False)] = True   # 随机 50%
    comp, cscales = compress_channels(packed, scales, keep)
    idx = [i for i in range(C) if keep[i]]

    # 充分预热两条路径（线程池/页缓存）
    for _ in range(6):
        K.gemm_i4_f32(packed, scales, x, R, C, 1)
        K.gemm_i4_f32_sparse(comp, cscales, idx, x, R, C, 1)

    # 交替测量 3 轮取中位数（降低机器状态漂移影响）
    dts_d, dts_s = [], []
    for _ in range(3):
        t0 = time.time()
        for _ in range(10):
            K.gemm_i4_f32(packed, scales, x, R, C, 1)
        dts_d.append((time.time() - t0) / 10)
        t0 = time.time()
        for _ in range(10):
            K.gemm_i4_f32_sparse(comp, cscales, idx, x, R, C, 1)
        dts_s.append((time.time() - t0) / 10)
    t_dense = sorted(dts_d)[1]
    t_sparse = sorted(dts_s)[1]
    speedup = t_dense / t_sparse
    # 稳健断言: 50% 字节至少应有 >1.15x（同效率理论 2x, 保守阈值防抖动）
    assert speedup > 1.15, f"稀疏无加速: {speedup:.2f}x (dense {t_dense*1000:.2f}ms, sparse {t_sparse*1000:.2f}ms)"
    ok("稀疏加速(50%剪枝)", True,
       f"(dense {t_dense*1000:.2f}ms -> sparse {t_sparse*1000:.2f}ms "
       f"= x{speedup:.2f}, 字节 {len(comp)/len(packed):.0%})")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.10 剪枝/稀疏自测")
    test_sparse_kernel_math()
    test_prune_quality()
    test_sparse_speed()
    print(f"\n全部通过 ({PASS} 项)")
