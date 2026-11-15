"""GPU int4 内核 vs CPU AVX2 int4 内核 vs torch fp32 —— 多尺寸扫描

用法（仓库根目录）：
    python examples/bench_gpu_kernel.py
输出用于 README 的诚实性能对比。无 GPU 时自动跳过 GPU 列。
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from acorn import gpu_int4 as GI
from acorn import _kernels as K
from acorn.pack import quantize_int4_blocks

print("GPU:", GI.info())
print()

HAS_GPU = GI.available()
try:
    import torch
except Exception:
    torch = None


def bench(fn, n=20, warm=5, trials=3):
    """多次取最小值：抵抗系统后台负载（其他进程抢 CPU/GPU）的噪声。"""
    best = None
    for _ in range(trials):
        for _ in range(warm):
            fn()
        if HAS_GPU and torch is not None:
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            fn()
        if HAS_GPU and torch is not None:
            torch.cuda.synchronize()
        dt = (time.time() - t0) / n
        best = dt if best is None else min(best, dt)
    return best


print(f"{'R x C':>12} | {'GPU int4':>22} | {'CPU int4':>22} | "
      f"{'torch fp32':>22} | GPU/CPU")
print("-" * 108)

rows = []
for (R, C) in [(1024, 1024), (2048, 2048), (4096, 4096), (4096, 11008),
                (4096, 14336), (8192, 8192)]:
    rng = np.random.default_rng(0)
    W = rng.standard_normal((R, C)) * 0.02
    packed, scales = quantize_int4_blocks(W)
    x = rng.standard_normal((1, R)).astype(np.float32)
    row_bytes = (R + 1) // 2
    nbytes = len(packed)

    t_cpu = bench(lambda: K.gemm_i4_f32(packed, scales, x, R, C, 1))

    t_gpu = None
    if HAS_GPU and torch is not None:
        d_w = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy()).cuda()
        d_s = torch.from_numpy(np.asarray(scales, dtype=np.float32)).cuda()
        d_x = torch.from_numpy(x.reshape(-1).copy()).cuda()
        d_y = torch.zeros(C, dtype=torch.float32, device="cuda")
        t_gpu = bench(lambda: GI.int4_gemv(d_w, d_s, d_x, d_y, C, R, row_bytes))

    t_t = None
    if torch is not None:
        Wt = torch.from_numpy(W.astype(np.float32)).cuda()
        xt = torch.from_numpy(x.reshape(-1).copy()).cuda()
        t_t = bench(lambda: xt @ Wt)

    def fmt(t, nb):
        if t is None:
            return "n/a"
        return f"{t*1000:7.2f}ms {nb/t/1e9:6.1f}GB/s"

    ratio = (t_cpu / t_gpu) if (t_gpu and t_cpu) else None
    print(f"{R:5d} x {C:<5d} | {fmt(t_gpu, nbytes):>22} | "
          f"{fmt(t_cpu, nbytes):>22} | {fmt(t_t, R*C*4):>22} | "
          f"{('x%.2f' % ratio) if ratio else 'n/a'}")
    rows.append((R, C, t_gpu, t_cpu, t_t))

if rows:
    print()
    sp = [r[2] / r[3] for r in rows if r[2] and r[3]]
    if sp:
        print(f"GPU/CPU int4 速度比: 最小 x{min(sp):.2f}  中位 "
              f"x{np.median(sp):.2f}  最大 x{max(sp):.2f}")
    st = [r[2] / r[4] for r in rows if r[2] and r[4]]
    if st:
        print(f"GPU int4 vs torch fp32: 最小 x{min(st):.2f}  中位 "
              f"x{np.median(st):.2f}  最大 x{max(st):.2f}")
