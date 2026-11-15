"""
acorn.gpu_kernels — 自研 CUDA int4 内核（numba JIT，运行时编译，无需 nvcc）
============================================================================
为什么用 numba: torch 的 CUDA wheel 自带 NVRTC/NVVM, numba 直接用它编译 PTX,
因此**无需安装 CUDA Toolkit**（Windows 上更友好）。

内核 1: int4 GEMV   y[o] = scale[o] * sum_i q4(w[o][i]) * x[i]
   - 权重布局: 通道 o 的 int4 值连续存放（我们的 blocks 布局）
   - 每个 block 负责一个输出通道, 线程并行累加
   - nibble 在线解包（不物化 fp 权重）

内核 2: int4 GEMM   Y[r][o] = scale[o] * sum_i q4(W[o][i]) * X[r][i]
   - prefill 用（多行）
"""
from __future__ import annotations

import os

try:
    from numba import cuda
    import numba
    HAS_NUMBA_CUDA = True
except Exception:
    cuda = None
    numba = None
    HAS_NUMBA_CUDA = False

_INT4_LOOKUP = None


def _make_lookup():
    """nibble -> 有符号值 (-8..7) 的查表（放到 device 常量内存）。"""
    global _INT4_LOOKUP
    if _INT4_LOOKUP is None:
        import numpy as np
        _INT4_LOOKUP = cuda.const.array_like(
            np.arange(-8, 8, dtype=np.int8))
    return _INT4_LOOKUP


if HAS_NUMBA_CUDA:

    @cuda.jit(device=True, inline="always")
    def _nibble(b, hi):
        """从字节 b 取 nibble: hi=True 取高 4 位。"""
        v = b & 0x0F
        if hi:
            v = (b >> 4) & 0x0F
        if v > 7:
            v = v - 16
        return v

    @cuda.jit
    def int4_gemv_kernel(w_packed, scales, x, y, in_dim, out_dim, row_bytes):
        """每个 block 一个输出通道; 线程并行累加 in_dim 项。

        w_packed: uint8 [out_dim, row_bytes] (每通道 int4 连续)
        x: float32 [in_dim]   (单行)
        y: float32 [out_dim]
        """
        o = cuda.blockIdx.x
        if o >= out_dim:
            return
        base = o * row_bytes
        acc = cuda.local.array(64, numba.float32)
        tid = cuda.threadIdx.x
        nthreads = cuda.blockDim.x
        s = cuda.shared.array(64, numba.float32)
        s[tid] = 0.0
        i = tid
        while i < in_dim:
            b = w_packed[base + (i >> 1)]
            hi = (i & 1) == 1
            q = _nibble(b, hi)
            s[tid] += q * x[i]
            i += nthreads
        cuda.syncthreads()
        # 归约
        stride = nthreads // 2
        while stride > 0:
            if tid < stride:
                s[tid] += s[tid + stride]
            cuda.syncthreads()
            stride //= 2
        if tid == 0:
            y[o] = s[0] * scales[o]

    @cuda.jit
    def int4_gemm_kernel(w_packed, scales, x, y, in_dim, out_dim, row_bytes):
        """多行 GEMM: y[r][o] = scale[o] * sum_i q4(W[o][i]) * X[r][i]"""
        o = cuda.blockIdx.x
        r = cuda.blockIdx.y
        if o >= out_dim:
            return
        base = o * row_bytes
        acc = cuda.local.array(64, numba.float32)
        tid = cuda.threadIdx.x
        nthreads = cuda.blockDim.x
        s = cuda.shared.array(64, numba.float32)
        s[tid] = 0.0
        i = tid
        while i < in_dim:
            b = w_packed[base + (i >> 1)]
            hi = (i & 1) == 1
            q = _nibble(b, hi)
            s[tid] += q * x[r * in_dim + i]
            i += nthreads
        cuda.syncthreads()
        stride = nthreads // 2
        while stride > 0:
            if tid < stride:
                s[tid] += s[tid + stride]
            cuda.syncthreads()
            stride //= 2
        if tid == 0:
            y[r * out_dim + o] = s[0] * scales[o]


def available() -> bool:
    if not HAS_NUMBA_CUDA:
        return False
    try:
        cuda.get_current_device()
        return True
    except Exception:
        return False


def info() -> dict:
    if not available():
        return {"available": False, "reason": "numba-cuda 不可用"}
    try:
        dev = cuda.get_current_device()
        return {"available": True, "device": dev.name.decode()
                if isinstance(dev.name, bytes) else str(dev.name),
                "cc": dev.compute_capability,
                "backend": "numba-jit (NVRTC/NVVM, 无需 nvcc)"}
    except Exception as e:
        return {"available": False, "reason": str(e)}
