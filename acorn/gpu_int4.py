"""
acorn.gpu_int4 — 自研 CUDA int4 内核（NVRTC 运行时编译，无需 nvcc）
======================================================================
为什么能不用 CUDA Toolkit: PyTorch 的 CUDA wheel 自带 NVRTC, 我们用 ctypes
调用它把 CUDA C++ 源码编译成 PTX, 再用驱动 API (nvcuda.dll) 加载执行 ——
整条链路零安装, Windows 友好。

内核: int4 GEMV   y[o] = scale[o] * Σ_i q4(w[o][i]) * x[i]
  - 权重: 每通道 int4 连续 (我们的 blocks 布局), 永不反量化成 fp
  - 每个 block 负责一个输出通道, 块内线程并行 + shared memory 归约
"""
from __future__ import annotations

import ctypes
import os
import threading

_LOCK = threading.Lock()
_STATE = {"lib": None, "driver": None, "module": None, "func": None,
          "err": None}

CUDA_SRC = r'''
extern "C" __global__ void int4_gather(const unsigned char* __restrict__ w,
                                        const float* __restrict__ scales,
                                        const int* __restrict__ idx,
                                        float* __restrict__ out,
                                        int d, int V, int row_bytes, int n) {
    int i = blockIdx.x;
    if (i >= n) return;
    int v = idx[i];
    if (v < 0 || v >= V) v = 0;
    const unsigned char* wp = w + (size_t)v * (size_t)row_bytes;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float sc = scales[v];
    for (int j = tid; j < d; j += nthreads) {
        unsigned char b = wp[j >> 1];
        int q = (j & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
        if (q > 7) q -= 16;
        out[(size_t)i * (size_t)d + (size_t)j] = (float)q * sc;
    }
}

/* 变体实测(4096x11008, P620):
 *   逐字节+4路ILP(旧): 12.0 GB/s | +shared x: 7.2 | uint4向量化: 5.0
 *   ushort 加载:       9.9      | 逐字节+8路ILP: 13.9  <- 胜出
 * 教训: 该内核是访存延迟受限, 提高"在途加载数"(MLP)才有效;
 *       向量化/共享内存驻留在 Pascal 上反而劣化。 */
extern "C" __global__ void int4_gemv(const unsigned char* __restrict__ w,
                                      const float* __restrict__ scales,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int in_dim, int out_dim, int row_bytes) {
    __shared__ float s[32];
    int o = blockIdx.x;
    if (o >= out_dim) return;
    const unsigned char* wp = w + (size_t)o * (size_t)row_bytes;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float acc = 0.0f;
    int i = tid;
#define ACORN_STEP(m) { \
    unsigned char b = wp[(i + m * (long)nthreads) >> 1]; \
    int v = ((i + m * (long)nthreads) & 1) ? ((b >> 4) & 0xF) : (b & 0xF); \
    if (v > 7) v -= 16; \
    acc += (float)v * x[i + m * (long)nthreads]; }
    for (; i + 7L * nthreads < in_dim; i += 8L * nthreads) {
        ACORN_STEP(0) ACORN_STEP(1) ACORN_STEP(2) ACORN_STEP(3)
        ACORN_STEP(4) ACORN_STEP(5) ACORN_STEP(6) ACORN_STEP(7)
    }
#undef ACORN_STEP
    for (; i < in_dim; i += nthreads) {
        unsigned char b = wp[i >> 1];
        int v = (i & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
        if (v > 7) v -= 16;
        acc += (float)v * x[i];
    }
    /* warp shuffle 归约 + 跨 warp 共享内存 */
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) s[warp] = acc;
    __syncthreads();
    int nwarps = (nthreads + 31) / 32;
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < nwarps; w++) t += s[w];
        y[o] = t * scales[o];
    }
}

extern "C" __global__ void int4_gemm(const unsigned char* __restrict__ w,
                                      const float* __restrict__ scales,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int in_dim, int out_dim, int row_bytes) {
    __shared__ float s[32];
    int o = blockIdx.x;
    int r = blockIdx.y;
    if (o >= out_dim) return;
    const unsigned char* wp = w + (size_t)o * (size_t)row_bytes;
    const float* xr = x + (size_t)r * (size_t)in_dim;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float acc = 0.0f;
    int i = tid;
#define ACORN_STEP(m) { \
    unsigned char b = wp[(i + m * (long)nthreads) >> 1]; \
    int v = ((i + m * (long)nthreads) & 1) ? ((b >> 4) & 0xF) : (b & 0xF); \
    if (v > 7) v -= 16; \
    acc += (float)v * xr[i + m * (long)nthreads]; }
    for (; i + 7L * nthreads < in_dim; i += 8L * nthreads) {
        ACORN_STEP(0) ACORN_STEP(1) ACORN_STEP(2) ACORN_STEP(3)
        ACORN_STEP(4) ACORN_STEP(5) ACORN_STEP(6) ACORN_STEP(7)
    }
#undef ACORN_STEP
    for (; i < in_dim; i += nthreads) {
        unsigned char b = wp[i >> 1];
        int v = (i & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
        if (v > 7) v -= 16;
        acc += (float)v * xr[i];
    }
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) s[warp] = acc;
    __syncthreads();
    int nwarps = (nthreads + 31) / 32;
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < nwarps; w++) t += s[w];
        y[(size_t)r * (size_t)out_dim + (size_t)o] = t * scales[o];
    }
}
'''


def _torch_lib_dir():
    import torch
    return os.path.join(os.path.dirname(torch.__file__), "lib")


def _find_nvrtc():
    d = _torch_lib_dir()
    for name in ("nvrtc64_120_0.dll", "nvrtc64_126_0.dll", "nvrtc64_112_0.dll",
                 "caffe2_nvrtc.dll"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            try:
                return ctypes.CDLL(p)
            except Exception:
                continue
    return None


def _find_driver():
    for name in ("nvcuda.dll", "libcuda.dll", "libcuda.so.1", "libcuda.so"):
        try:
            return ctypes.CDLL(name)
        except Exception:
            continue
    return None


def _init():
    if _STATE["func"] is not None:
        return True
    if _STATE["err"]:
        return False
    with _LOCK:
        if _STATE["func"] is not None:
            return True
        try:
            nvrtc = _find_nvrtc()
            drv = _find_driver()
            if nvrtc is None or drv is None:
                _STATE["err"] = "缺少 NVRTC 或驱动库"
                return False
            _STATE["lib"] = nvrtc
            _STATE["driver"] = drv

            prog = ctypes.c_void_p()
            nvrtc.nvrtcCreateProgram.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
                ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_char_p)]
            nvrtc.nvrtcCreateProgram(ctypes.byref(prog),
                                     CUDA_SRC.encode(), b"acorn_int4.cu",
                                     0, None, None)
            # 架构: 从 torch 拿设备 CC
            import torch
            major, minor = torch.cuda.get_device_capability(0)
            arch = f"--gpu-architecture=compute_{major}{minor}".encode()
            nvrtc.nvrtcCompileProgram.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            opts = [arch, b"-default-device"]
            rc = nvrtc.nvrtcCompileProgram(
                prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
            if rc != 0:
                logsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(logsz))
                logbuf = ctypes.create_string_buffer(logsz.value)
                nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                nvrtc.nvrtcGetProgramLog(prog, logbuf)
                _STATE["err"] = f"NVRTC 编译失败: {logbuf.value.decode(errors='replace')}"
                return False
            sz = ctypes.c_size_t()
            nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p,
                                              ctypes.POINTER(ctypes.c_size_t)]
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
            buf = ctypes.create_string_buffer(sz.value)
            nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            nvrtc.nvrtcGetPTX(prog, buf)

            drv = _STATE["driver"]
            # 必须先建立 CUDA context（torch 懒初始化: 之前没有当前 context
            # 时 cuModuleLoadData 会返回 201 INVALID_IMAGE）
            import torch
            torch.zeros(1, device="cuda")
            torch.cuda.synchronize()
            mod = ctypes.c_void_p()
            drv.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                             ctypes.c_char_p]
            drv.cuModuleLoadData.restype = ctypes.c_int
            rc = drv.cuModuleLoadData(ctypes.byref(mod), buf.value)
            if rc != 0:
                _STATE["err"] = f"cuModuleLoadData 失败: {rc}"
                return False
            fn = ctypes.c_void_p()
            drv.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                                ctypes.c_void_p, ctypes.c_char_p]
            drv.cuModuleGetFunction.restype = ctypes.c_int
            rc = drv.cuModuleGetFunction(ctypes.byref(fn), mod, b"int4_gemv")
            if rc != 0:
                _STATE["err"] = f"cuModuleGetFunction 失败: {rc}"
                return False
            fn2 = ctypes.c_void_p()
            rc2 = drv.cuModuleGetFunction(ctypes.byref(fn2), mod, b"int4_gemm")
            _STATE["func_gemm"] = fn2 if rc2 == 0 else None
            fn3 = ctypes.c_void_p()
            rc3 = drv.cuModuleGetFunction(ctypes.byref(fn3), mod, b"int4_gather")
            _STATE["func_gather"] = fn3 if rc3 == 0 else None
            drv.cuLaunchKernel.argtypes = [
                ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p)]
            drv.cuLaunchKernel.restype = ctypes.c_int
            _STATE["module"] = mod
            _STATE["func"] = fn
            return True
        except Exception as e:
            _STATE["err"] = f"{type(e).__name__}: {e}"
            return False


def available() -> bool:
    if _STATE["err"]:
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
    except Exception:
        return False
    return _init()


def info() -> dict:
    ok = available()
    d = {"available": ok, "err": _STATE["err"]}
    if ok:
        try:
            import torch
            d["device"] = torch.cuda.get_device_name(0)
            d["cc"] = torch.cuda.get_device_capability(0)
            d["toolchain"] = "NVRTC (torch 自带) + CUDA 驱动 API, 无需 nvcc"
        except Exception as e:
            d["err"] = str(e)
    return d


def int4_gemv(w, scales, x, y, out_dim, in_dim, row_bytes, threads=128):
    """GPU int4 GEMV。w/scales/x/y 均为 torch CUDA 张量。"""
    if not available():
        raise RuntimeError(f"GPU int4 内核不可用: {_STATE['err']}")
    import torch
    drv = _STATE["driver"]
    func = _STATE["func"]
    grid = (out_dim, 1, 1)
    block = (threads, 1, 1)
    # 参数数组: 每个参数取地址
    a_w = ctypes.c_void_p(w.data_ptr())
    a_s = ctypes.c_void_p(scales.data_ptr())
    a_x = ctypes.c_void_p(x.data_ptr())
    a_y = ctypes.c_void_p(y.data_ptr())
    c_in = ctypes.c_int(int(in_dim))
    c_out = ctypes.c_int(int(out_dim))
    c_rb = ctypes.c_int(int(row_bytes))
    params = (ctypes.c_void_p * 7)(
        ctypes.cast(ctypes.byref(a_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_x), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_y), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_in), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rb), ctypes.c_void_p),
    )
    stream = torch.cuda.current_stream().cuda_stream
    rc = drv.cuLaunchKernel(func, grid[0], grid[1], grid[2],
                            block[0], block[1], block[2], 0,
                            ctypes.c_void_p(stream), params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败: {rc}")
    return y


def int4_gather(w, scales, idx, out, d, V, row_bytes, threads=128):
    """GPU int4 gather: 取若干行(按 token id)并反量化。"""
    if not available():
        raise RuntimeError(f"GPU int4 内核不可用: {_STATE['err']}")
    import torch
    drv = _STATE["driver"]
    func = _STATE.get("func_gather")
    if func is None:
        raise RuntimeError("int4_gather 不可用")
    a_w = ctypes.c_void_p(w.data_ptr())
    a_s = ctypes.c_void_p(scales.data_ptr())
    a_i = ctypes.c_void_p(idx.data_ptr())
    a_o = ctypes.c_void_p(out.data_ptr())
    c_d = ctypes.c_int(int(d))
    c_v = ctypes.c_int(int(V))
    c_rb = ctypes.c_int(int(row_bytes))
    c_n = ctypes.c_int(int(idx.shape[0]))
    params = (ctypes.c_void_p * 8)(
        ctypes.cast(ctypes.byref(a_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_i), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
    )
    stream = torch.cuda.current_stream().cuda_stream
    rc = drv.cuLaunchKernel(func, int(idx.shape[0]), 1, 1, threads, 1, 1, 0,
                            ctypes.c_void_p(stream), params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(gather) 失败: {rc}")
    return out


def int4_gemm(w, scales, x, y, out_dim, in_dim, row_bytes, rows=1, threads=128):
    """GPU int4 GEMM (多行, prefill 用)。x: (rows, in_dim) 一维展平。"""
    if not available():
        raise RuntimeError(f"GPU int4 内核不可用: {_STATE['err']}")
    import torch
    drv = _STATE["driver"]
    func = _STATE.get("func_gemm")
    if func is None:
        raise RuntimeError("int4_gemm 不可用")
    a_w = ctypes.c_void_p(w.data_ptr())
    a_s = ctypes.c_void_p(scales.data_ptr())
    a_x = ctypes.c_void_p(x.data_ptr())
    a_y = ctypes.c_void_p(y.data_ptr())
    c_in = ctypes.c_int(int(in_dim))
    c_out = ctypes.c_int(int(out_dim))
    c_rb = ctypes.c_int(int(row_bytes))
    params = (ctypes.c_void_p * 7)(
        ctypes.cast(ctypes.byref(a_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_x), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_y), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_in), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rb), ctypes.c_void_p),
    )
    stream = torch.cuda.current_stream().cuda_stream
    rc = drv.cuLaunchKernel(func, out_dim, rows, 1, threads, 1, 1, 0,
                            ctypes.c_void_p(stream), params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(gemm) 失败: {rc}")
    return y
