"""
test_v03.py — v0.3 原生内核与压缩态推理自测
=============================================
运行: python tests/test_v03.py

覆盖:
  1. 内核数值正确性: native vs numpy 参考（多尺寸）
  2. 内核 gather: 嵌入表按 token 取行与参考一致
  3. 压缩态推理: 加载后权重保持 int4（内存 0.5B/参数），不物化
  4. 端到端: int4 模型输出与 fp 模型一致（量化误差内）
  5. 纯 Python 路径在无内核时仍可工作（强制回退）
  6. 性能基准: 内核 vs numpy 回退 vs fp32 BLAS
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import _autograd as ag  # noqa: E402
from acorn import _ops as ops  # noqa: E402
from acorn import _kernels as K  # noqa: E402
from acorn.pack import (Int4Tensor, dequantize_int4_blocks,  # noqa: E402
                        quantize_int4_blocks)

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_kernel_math():
    """native 内核 vs numpy 参考（分块反量化）"""
    if not K.available():
        print("  [skip] native 内核不可用（无编译器），跳过数值对照")
        return
    import numpy as np
    rng = np.random.default_rng(0)
    for R, C in [(64, 64), (256, 128), (1024, 512)]:
        W = rng.standard_normal((R, C)).astype("float64") * 0.05
        packed, scales = quantize_int4_blocks(W)
        x = rng.standard_normal((1, R)).astype(np.float32)
        ref = x.astype(np.float64) @ np.asarray(dequantize_int4_blocks(packed, scales, (R, C)))
        y = K.gemm_i4_f32(packed, scales, x, R, C, 1)
        rel = float(np.abs(y - ref).max() / (np.abs(ref).max() + 1e-12))
        assert rel < 1e-5, f"R={R} C={C} rel={rel}"
    ok("内核数值正确性", True, "(3 组尺寸, rel < 1e-5)")


def test_kernel_gather():
    """嵌入表 gather vs numpy 参考"""
    import numpy as np
    rng = np.random.default_rng(1)
    d, V = 64, 28
    E = rng.standard_normal((V, d)).astype("float64") * 0.1
    # 嵌入表以 (d, V) 转置存储 -> 块 = token 行
    packed, scales = quantize_int4_blocks(E.T)
    idx = [3, 7, 7, 0, 27]
    out = K.gather_i4_f32(packed, scales, idx, d, V)
    ref = np.asarray(dequantize_int4_blocks(packed, scales, (d, V))).T
    ref_rows = np.asarray([ref[i] for i in idx])
    diff = float(np.abs(out - ref_rows).max())
    assert diff < 1e-6, f"gather 误差 {diff}"
    ok("内核 gather", True, f"(max diff {diff:.2e})")


def test_compressed_state():
    """加载后权重保持 int4 压缩态 —— 内存 0.5 B/参数"""
    model = acorn.train(steps=4, verbose=False)
    acorn.pack(model, "t_v03.acorn", verbose=False)
    qm = acorn.load("t_v03.acorn")
    n_int4 = 0
    n_params_int4 = 0
    total_bytes = 0
    for name, t in qm._model.params.items():
        if isinstance(t, Int4Tensor):
            n_int4 += 1
            n_params_int4 += t.in_dim * t.out_dim
            total_bytes += t.nbytes()
        else:
            total_bytes += ops.numel(t) * 4
    # 期望: 几乎所有矩阵权重都是 int4
    assert n_int4 >= 5, f"int4 张量太少: {n_int4}"
    # int4 权重占全部矩阵参数的大头
    mat_params = sum(t.in_dim * t.out_dim for t in qm._model.params.values()
                     if isinstance(t, Int4Tensor))
    assert mat_params / model.num_params() > 0.9, "矩阵参数未全部 int4"
    fp32_bytes = model.num_params() * 4
    assert total_bytes < fp32_bytes * 0.25, f"常驻内存未压缩: {total_bytes} vs {fp32_bytes}"
    os.remove("t_v03.acorn")
    ok("压缩态常驻", True, f"({n_int4} 个 int4 张量, 常驻 {total_bytes/1024:.1f}KB "
                          f"= fp32 的 {total_bytes/fp32_bytes:.1%})")


def test_end_to_end():
    """int4 模型输出 vs fp 模型（量化误差内）"""
    model = acorn.train(steps=12, verbose=False)
    ids = model.encode("Acorn: ")
    fp = model.forward(ids)
    fp = fp.data if isinstance(fp, ag.Node) else fp

    acorn.pack(model, "t_v03b.acorn", verbose=False)
    qm = acorn.load("t_v03b.acorn")
    q = qm.forward(ids)
    if ops.HAS_NUMPY:
        import numpy as np
        fpa, qa = np.asarray(fp), np.asarray(q)
        rel = float(np.linalg.norm(fpa - qa) / (np.linalg.norm(fpa) + 1e-12))
        cos = float((fpa.ravel() @ qa.ravel()) /
                    (np.linalg.norm(fpa) * np.linalg.norm(qa) + 1e-12))
        agree = float((fpa.argmax(axis=1) == qa.argmax(axis=1)).mean())
    else:
        diff = max(abs(a - b) for ra, rb in zip(fp, q) for a, b in zip(ra, rb))
        rel = diff / (max(abs(v) for row in fp for v in row) + 1e-12)
        cos, agree = 1.0 - rel, 0.0
        for ra, rb in zip(fp, q):
            agree += 1.0 if ra.index(max(ra)) == rb.index(max(rb)) else 0.0
        agree /= len(fp)
    # int4 量化的固有损失（12 步训练的玩具模型上约为 30% Frobenius / 0.95 余弦）
    assert rel < 0.40, f"int4 输出偏差过大: rel={rel}"
    assert cos > 0.90, f"方向偏离过大: cos={cos}"
    assert agree >= 0.80, f"top-1 一致率过低: {agree}"
    os.remove("t_v03b.acorn")
    ok("端到端 int4 推理", True,
       f"(Frobenius rel={rel:.3f}, cos={cos:.3f}, top-1 一致 {agree:.0%})")


def test_numpy_fallback_path():
    """强制 NumPy 回退路径也能工作（无编译器场景）"""
    import numpy as np
    rng = np.random.default_rng(2)
    R, C = 128, 64
    W = rng.standard_normal((R, C)) * 0.05
    packed, scales = quantize_int4_blocks(W)
    x = rng.standard_normal((1, R)).astype(np.float32)
    ref = x.astype(np.float64) @ np.asarray(dequantize_int4_blocks(packed, scales, (R, C)))
    y = K._gemm_numpy(packed, scales, x, R, C, 1)
    rel = float(np.abs(y - ref).max() / (np.abs(ref).max() + 1e-12))
    assert rel < 1e-5, f"numpy 回退误差 {rel}"
    ok("NumPy 回退路径", True, f"(rel {rel:.1e})")


def test_performance():
    """性能：内核 vs numpy 回退 vs fp32 BLAS"""
    if not K.available():
        print("  [skip] 无原生内核，跳过性能测试")
        return
    import numpy as np
    R = C = 2048
    rng = np.random.default_rng(3)
    W = rng.standard_normal((R, C)).astype("float32") * 0.02
    packed, scales = quantize_int4_blocks(W)
    x = rng.standard_normal((1, R)).astype(np.float32)

    K.gemm_i4_f32(packed, scales, x, R, C, 1, nthreads=1)
    t0 = time.time()
    for _ in range(10):
        K.gemm_i4_f32(packed, scales, x, R, C, 1, nthreads=1)
    t_native = (time.time() - t0) / 10

    t0 = time.time()
    for _ in range(2):
        K._gemm_numpy(packed, scales, x, R, C, 1)
    t_np = (time.time() - t0) / 2

    Wf = W.copy()
    t0 = time.time()
    for _ in range(10):
        x @ Wf
    t_blas = (time.time() - t0) / 10

    assert t_native < t_np, "内核应快于 numpy 回退"
    assert t_native < t_blas, "内核应快于 fp32 BLAS（且内存少 8x）"
    gb = len(packed) / t_native / 1e9
    ok("性能基准", True,
       f"(native {t_native*1000:.2f}ms = {gb:.1f}GB/s | numpy回退 {t_np*1000:.1f}ms "
       f"| fp32 BLAS {t_blas*1000:.2f}ms) -> vs BLAS x{t_blas/t_native:.1f}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.3 自测 | 内核: {K.info()}")
    test_kernel_math()
    test_kernel_gather()
    test_compressed_state()
    test_end_to_end()
    test_numpy_fallback_path()
    test_performance()
    print(f"\n全部通过 ({PASS} 项)")
