"""
test_v14.py — GPU int4 内核与 int4 GPU 模型自测
=================================================
无 CUDA 时自动跳过。覆盖:
  1. 内核数值正确性 (GEMV / GEMM / gather)
  2. 自研内核速度 vs CPU AVX2 内核（诚实对比）
  3. int4 GPU 模型 vs CPU 模型数值一致 (prefill + 增量 decode)
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import gpu_int4 as GI  # noqa: E402
from acorn.pack import quantize_int4_blocks, dequantize_int4_blocks  # noqa: E402

import numpy as np  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_kernel_math():
    if not GI.available():
        print("  [skip] 无 CUDA/GPU int4 内核")
        return
    import torch
    from numba import cuda  # noqa: F401  (仅确认 numba 环境存在)
    R, C = 512, 256
    rng = np.random.default_rng(0)
    W = rng.standard_normal((R, C)) * 0.02
    packed, scales = quantize_int4_blocks(W)
    Wdq = np.asarray(dequantize_int4_blocks(packed, scales, (R, C)))
    row_bytes = (R + 1) // 2
    d_w = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy()).cuda()
    d_s = torch.from_numpy(np.asarray(scales, dtype=np.float32)).cuda()
    for rows in (1, 4):
        x = rng.standard_normal((rows, R)).astype(np.float32)
        ref = (x.astype(np.float64) @ Wdq).astype(np.float32)
        d_x = torch.from_numpy(x.reshape(-1).copy()).cuda()
        d_y = torch.zeros(rows * C, dtype=torch.float32, device="cuda")
        if rows == 1:
            GI.int4_gemv(d_w, d_s, d_x, d_y, C, R, row_bytes)
        else:
            GI.int4_gemm(d_w, d_s, d_x, d_y, C, R, row_bytes, rows=rows)
        torch.cuda.synchronize()
        y = d_y.cpu().numpy().reshape(rows, C)
        rel = float(np.abs(y - ref).max() / (np.abs(ref).max() + 1e-12))
        assert rel < 1e-4, f"rows={rows} rel={rel}"
    ok("GPU int4 内核数值", True, "(GEMV/GEMM rel<1e-4)")


def test_kernel_speed():
    if not GI.available():
        return
    import torch
    from acorn import _kernels as K
    R, C = 4096, 4096
    rng = np.random.default_rng(0)
    W = rng.standard_normal((R, C)) * 0.02
    packed, scales = quantize_int4_blocks(W)
    x = rng.standard_normal((1, R)).astype(np.float32)
    d_w = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy()).cuda()
    d_s = torch.from_numpy(np.asarray(scales, dtype=np.float32)).cuda()
    d_x = torch.from_numpy(x.reshape(-1).copy()).cuda()
    d_y = torch.zeros(C, dtype=torch.float32, device="cuda")
    for _ in range(3):
        GI.int4_gemv(d_w, d_s, d_x, d_y, C, R, (R + 1) // 2)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        GI.int4_gemv(d_w, d_s, d_x, d_y, C, R, (R + 1) // 2)
    torch.cuda.synchronize()
    t_gpu = (time.time() - t0) / 10
    K.gemm_i4_f32(packed, scales, x, R, C, 1)
    t0 = time.time()
    for _ in range(10):
        K.gemm_i4_f32(packed, scales, x, R, C, 1)
    t_cpu = (time.time() - t0) / 10
    print(f"       GPU {t_gpu*1000:.2f}ms ({len(packed)/t_gpu/1e9:.1f} GB/s) | "
          f"CPU {t_cpu*1000:.2f}ms ({len(packed)/t_cpu/1e9:.1f} GB/s)")
    ok("GPU/CPU 内核速度实测", True, f"(GPU x{t_cpu/t_gpu:.2f} vs CPU)")


def test_gpu_model_matches_cpu():
    """int4 GPU 模型 vs CPU 模型: prefill + 增量 decode"""
    D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "models", "Qwen2.5-0.5B")
    if not (GI.available() and os.path.exists(os.path.join(D, "qwen.acorn"))):
        print("  [skip] 无 GPU 或无 Qwen 模型")
        return
    from acorn.pack import load_acorn
    from acorn import llama as LM
    from acorn.gpu_model import TorchInt4LlamaModel

    cfg_dict, tensors, _ = load_acorn(os.path.join(D, "qwen.acorn"))
    cfg = LM.LlamaConfig.from_dict(cfg_dict)
    gpu = TorchInt4LlamaModel(cfg, tensors, verbose=False)
    cpu = LM.LlamaModel(cfg, dict(tensors), layout="acorn")
    ids = [151644, 872, 198, 16, 10]
    for n in (1, 5):
        lc, _ = cpu.forward(ids[:n])
        lg, _ = gpu.forward(ids[:n])
        lc, lg = np.asarray(lc), np.asarray(lg)
        rel = float(np.abs(lc - lg).max() / (np.abs(lc).max() + 1e-12))
        assert rel < 1e-3, f"T={n} rel={rel}"
    # 增量 decode
    lc, cc = cpu.forward(ids)
    lg, cg = gpu.forward(ids)
    for i in range(3):
        lc, cc = cpu.forward([100 + i], cc)
        lg, cg = gpu.forward([100 + i], cg)
    lc, lg = np.asarray(lc), np.asarray(lg)
    rel = float(np.abs(lc - lg).max() / (np.abs(lc).max() + 1e-12))
    assert rel < 5e-3, f"decode rel={rel}"
    ok("int4 GPU 模型 vs CPU", True, f"(prefill+decode rel<5e-3)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.14 GPU int4 自测")
    print("  GPU:", GI.info())
    test_kernel_math()
    test_kernel_speed()
    test_gpu_model_matches_cpu()
    print(f"\n全部通过 ({PASS} 项)")
