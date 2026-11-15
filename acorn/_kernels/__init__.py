"""
acorn._kernels — 可插拔原生内核后端 (L1)
==========================================
设计原则（对应 RUNTIME_PLAN §2 L1 层）：

  - **零依赖优先**：没有编译器 / 没有 NumPy 时，框架照常工作（纯 Python 回退）
  - **自动探测**：运行时检测 gcc / cl，检测 CPU 特性（AVX2/OpenMP）
  - **自动编译并缓存**：首次使用时编译 DLL 到用户缓存目录，之后直接加载
  - **数值一致**：原生内核与 NumPy 参考实现结果一致（测试验证 <1e-4 相对误差）

提供:
    gemm_i4_f32(packed, scales, x, in_dim, out_dim, rows) -> y
        融合 int4 在线解包 + SIMD 点积的 GEMM。绝不物化反量化矩阵。
    available() -> bool           原生内核是否可用
    info() -> dict               后端能力信息（AVX2/OpenMP/线程数/编译器）
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "acorn_int4.c")

_lib = None
_load_attempted = False
_build_error = None
_threads_override = None      # eco 档位设定的线程数(None = 自动)
_STATE = {"actq_ok": False}   # int8 激活路径自检结果


# --------------------------------------------------------------------------
# 编译
# --------------------------------------------------------------------------

def _cache_dir() -> str:
    base = os.environ.get("ACORN_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "acorn")
    os.makedirs(base, exist_ok=True)
    return base


def _find_compiler():
    """返回 (编译器路径, 风格) 或 (None, None)。"""
    if sys.platform == "win32":
        gcc = shutil.which("gcc") or shutil.which("x86_64-w64-mingw32-gcc")
        if gcc:
            return gcc, "gcc"
        # MSVC: 需要 vcvars 环境，直接找 cl.exe
        cl = shutil.which("cl")
        if cl:
            return cl, "msvc"
    else:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc:
            return cc, "cc"
    return None, None


def _compile() -> str | None:
    """编译 C 内核为共享库，返回库路径（失败返回 None）。

    缓存名含源码哈希: 源码升级后自动重编（曾因只按 platform+cpu 命名,
    升级 acorn 后仍加载旧内核 DLL —— 静默性能回退）。
    """
    cc, kind = _find_compiler()
    if not cc:
        return None
    out_dir = _cache_dir()
    try:
        with open(_SRC, "rb") as f:
            src_tag = hashlib.sha1(f.read()).hexdigest()[:10]
    except Exception:
        src_tag = "nosrc"
    tag = f"{sys.platform}_{os.cpu_count()}_{src_tag}"
    if kind == "gcc":
        name = "acorn_int4_gcc.dll" if sys.platform == "win32" else "libacorn_int4_gcc.so"
        lib_path = os.path.join(out_dir, f"{tag}_{name}")
    elif kind == "msvc":
        lib_path = os.path.join(out_dir, f"{tag}_acorn_int4_msvc.dll")
    else:
        name = "libacorn_int4_cc.so"
        lib_path = os.path.join(out_dir, f"{tag}_{name}")

    if os.path.exists(lib_path):
        return lib_path

    try:
        if kind == "gcc":
            flags = ["-O3", "-shared", "-funroll-loops"]
            # 优先带 OpenMP（多线程）；若编译器缺 libgomp 则回退单线程
            for extra in (["-fopenmp"], []):
                for march in (["-march=native"], ["-mavx2", "-mfma"], []):
                    cmd = [cc, *march, *extra, *flags, "-o", lib_path, _SRC]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
                    if r.returncode == 0 and os.path.exists(lib_path):
                        return lib_path
            return None
        if kind == "msvc":
            cmd = [cc, "/O2", "/LD", _SRC, "/Fe:" + lib_path, "/link", "/OUT:" + lib_path]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if r.returncode == 0 and os.path.exists(lib_path):
                return lib_path
        # 其它风格
        cmd = [cc, "-O3", "-shared", "-fPIC", "-o", lib_path, _SRC]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if r.returncode == 0 and os.path.exists(lib_path):
            return lib_path
    except Exception as e:  # 编译失败不应影响框架可用性
        global _build_error
        _build_error = repr(e)
    return None


# --------------------------------------------------------------------------
# 加载
# --------------------------------------------------------------------------

def _load():
    global _lib, _load_attempted, _build_error
    if _load_attempted:
        return _lib
    _load_attempted = True
    path = _compile()
    if not path:
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.acorn_gemm_i4_f32.restype = ctypes.c_int
        lib.acorn_gemm_i4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_int32,
        ]
        if hasattr(lib, "acorn_gemm_i4_f32_mt"):
            lib.acorn_gemm_i4_f32_mt.restype = ctypes.c_int
            lib.acorn_gemm_i4_f32_mt.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ]
        if hasattr(lib, "acorn_gemm_i3_f32"):
            lib.acorn_gemm_i3_f32.restype = ctypes.c_int
            lib.acorn_gemm_i3_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_int32,
            ]
        if hasattr(lib, "acorn_rms_norm_f32"):
            lib.acorn_rms_norm_f32.restype = ctypes.c_int
            lib.acorn_rms_norm_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ]
        if hasattr(lib, "acorn_gemm_i4_f32_sparse"):
            lib.acorn_gemm_i4_f32_sparse.restype = ctypes.c_int
            lib.acorn_gemm_i4_f32_sparse.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
            ]
        if hasattr(lib, "acorn_gemm_i4_f32_sparse_mt"):
            lib.acorn_gemm_i4_f32_sparse_mt.restype = ctypes.c_int
            lib.acorn_gemm_i4_f32_sparse_mt.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
            ]
        if hasattr(lib, "acorn_gather_i4_f32"):
            lib.acorn_gather_i4_f32.restype = ctypes.c_int
            lib.acorn_gather_i4_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ]
        lib.acorn_set_threads.argtypes = [ctypes.c_int32]
        lib.acorn_max_threads.restype = ctypes.c_int32
        lib.acorn_has_openmp.restype = ctypes.c_int32
        lib.acorn_has_avx2.restype = ctypes.c_int32
        _lib = lib
        try:
            lib.acorn_set_threads(auto_threads())
        except Exception:
            pass
        # int8 激活路径: 构建后自检(编译器可能编错 -> 宁可不启用)
        _STATE["actq_ok"] = False
        if hasattr(lib, "acorn_gemm_i4_f32_actq"):
            try:
                lib.acorn_gemm_i4_f32_actq.restype = ctypes.c_int
                lib.acorn_gemm_i4_f32_actq.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
                    ctypes.c_int32]
                _STATE["actq_ok"] = (False if os.environ.get("ACORN_SKIP_SELFTEST")
                                   else _self_test_actq())
            except Exception:
                _STATE["actq_ok"] = False
    except Exception as e:
        global _build_error
        _build_error = repr(e)
        _lib = None
    return _lib


def available() -> bool:
    return _load() is not None


def info() -> dict:
    lib = _load()
    out = {
        "native": lib is not None,
        "compiler": (_find_compiler()[0] or "none"),
        "build_error": _build_error,
    }
    if lib is not None:
        out["avx2"] = bool(lib.acorn_has_avx2())
        out["openmp"] = bool(lib.acorn_has_openmp())
        out["threads"] = int(lib.acorn_max_threads())
    else:
        out["avx2"] = False
        out["openmp"] = False
        out["threads"] = 1
    return out


def actq_available() -> bool:
    """int8 激活整数点积路径是否可用(构建期自检通过)。

    该路径用 vpmaddubsw/vpmaddwd(llama.cpp 同款技术), 但部分编译器
    (实测 TDM-GCC 10.3 @ -O2+ on Zen 2)会把它编错 -> 构建后自检,
    不通过就禁用, 绝不输出错误结果。
    """
    return bool(_STATE.get("actq_ok"))


def gemm_i4_f32_actq(packed: bytes, scales, x, in_dim: int, out_dim: int,
                      rows: int = 1, nthreads: int = None):
    """int4 权重 × int8 激活 的整数点积 GEMM(需 actq_available())。

    数值: 权重精确 int4; 激活整行量化到 int8(相对误差 ~0.4%/元素),
    实测 logits 相对偏差 ~1e-3(远小于 int4 权重本身的 ~7% 量化误差)。
    速度: 4096x11008 单线程 4.4 -> 22.8 GB/s(约 5x)。
    """
    lib = _load()
    if lib is None or not actq_available():
        raise RuntimeError("int8 激活路径不可用(构建期自检未通过)")
    import numpy as np
    xa = np.ascontiguousarray(x, dtype=np.float32)
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    ya = np.zeros((rows, out_dim), dtype=np.float32)
    sa = np.ascontiguousarray(scales, dtype=np.float32)
    pb = np.frombuffer(packed, dtype=np.uint8)
    nt = _resolve_threads(nthreads, out_dim, rows)
    lib.acorn_gemm_i4_f32_actq(
        ctypes.c_void_p(pb.ctypes.data), ctypes.c_void_p(sa.ctypes.data),
        ctypes.c_void_p(xa.ctypes.data), ctypes.c_void_p(ya.ctypes.data),
        ctypes.c_int32(in_dim), ctypes.c_int32(out_dim),
        ctypes.c_int32(rows), None, ctypes.c_int32(0), ctypes.c_int32(nt))
    return ya


_ACTQ_SELFTEST = r'''
import sys
sys.path.insert(0, %r)
import numpy as np
from acorn import _kernels as K
from acorn.pack import quantize_int4_blocks, dequantize_int4_blocks
rng = np.random.default_rng(0)
R, C = 64, 32
W = rng.standard_normal((R, C)).astype("float32") * 0.05
pk, sc = quantize_int4_blocks(W)
x = rng.standard_normal((1, R)).astype("float32")
ref = (x.astype(np.float64) @ np.asarray(
    dequantize_int4_blocks(pk, sc, (R, C))).astype(np.float32))
y = K.gemm_i4_f32_actq(pk, sc, x, R, C, 1)
rel = float(np.abs(y - ref).max() / (np.abs(ref).max() + 1e-12))
print("ACORN_SELFTEST_REL", rel)
'''


def _self_test_actq() -> bool:
    """构建后自检 int8 激活路径。

    必须【在子进程里】跑: 部分编译器把该 AVX2 序列编错时, 表现不只是
    "结果错误", 还可能是访问违例(直接把整个进程带崩)。
    """
    try:
        import subprocess
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env["ACORN_SKIP_SELFTEST"] = "1"       # 防止子进程递归自检
        env["PYTHONIOENCODING"] = "utf-8"
        r = subprocess.run([sys.executable, "-c", _ACTQ_SELFTEST % root],
                           cwd=root, env=env, capture_output=True, text=True,
                           timeout=180, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            return False
        for line in (r.stdout or "").splitlines():
            if line.startswith("ACORN_SELFTEST_REL"):
                return float(line.split()[-1]) < 1e-2
    except Exception:
        return False
    return False


def set_threads(n: int):
    """设置内核线程数（<=0 表示自动 = CPU 核数）。

    eco 档位通过这里控制真实模型的并行度（此前真实模型路径完全忽略
    线程设置, 一直跑满核 -> "静音档"名存实亡, 且风扇常响）。
    """
    global _threads_override
    if n is None or n <= 0:
        n = os.cpu_count() or 1
    _threads_override = int(n)
    lib = _load()
    if lib is None:
        return
    lib.acorn_set_threads(int(n))


def auto_threads() -> int:
    """自动线程数：CPU 核数（解码阶段带宽受限，多线程收益最大）。"""
    try:
        return max(1, os.cpu_count() or 1)
    except Exception:
        return 1


# --------------------------------------------------------------------------
# GEMM 入口
# --------------------------------------------------------------------------

def gemm_i4_f32(packed: bytes, scales, x, in_dim: int, out_dim: int, rows: int = 1,
                nthreads: int = None):
    """Y = X @ W^T，W 为 colmajor int4（每输出通道 in_dim 个权重连续）。

    packed: bytes（int4 打包流）
    scales: 每输出通道一个 scale
    x: (rows, in_dim) fp32
    nthreads: 并行线程数（None = 自动；rows=1 的 decode 场景收益最大）
    返回 (rows, out_dim) fp32
    """
    import numpy as np

    xa = np.ascontiguousarray(x, dtype=np.float32)
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    ya = np.zeros((rows, out_dim), dtype=np.float32)
    # scales 已是 numpy float32 时零拷贝; 是 Python list 才转换
    if isinstance(scales, np.ndarray):
        sa = np.ascontiguousarray(scales, dtype=np.float32)
    else:
        sa = np.ascontiguousarray(np.asarray(scales, dtype=np.float32),
                                  dtype=np.float32)

    lib = _load()
    if lib is not None:
        # packed 保持 bytes 生命周期（numpy 视图持有引用）
        pb = np.frombuffer(packed, dtype=np.uint8)
        nt = _resolve_threads(nthreads, out_dim, rows)
        if nt > 1 and hasattr(lib, "acorn_gemm_i4_f32_mt"):
            lib.acorn_gemm_i4_f32_mt(
                ctypes.c_void_p(pb.ctypes.data),
                ctypes.c_void_p(sa.ctypes.data),
                ctypes.c_void_p(xa.ctypes.data),
                ctypes.c_void_p(ya.ctypes.data),
                ctypes.c_int32(in_dim), ctypes.c_int32(out_dim),
                ctypes.c_int32(rows), None, ctypes.c_int32(0),
                ctypes.c_int32(nt),
            )
        else:
            lib.acorn_gemm_i4_f32(
                ctypes.c_void_p(pb.ctypes.data),
                ctypes.c_void_p(sa.ctypes.data),
                ctypes.c_void_p(xa.ctypes.data),
                ctypes.c_void_p(ya.ctypes.data),
                ctypes.c_int32(in_dim), ctypes.c_int32(out_dim),
                ctypes.c_int32(rows), None, ctypes.c_int32(0),
            )
        return ya

    # NumPy 回退：分块反量化（避免一次性物化整块权重）
    return _gemm_numpy(packed, scales, xa, in_dim, out_dim, rows)


def gemm_i4_f32_group(packed: bytes, scales, x, in_dim: int, out_dim: int,
                      rows: int = 1, group: int = 128, nthreads: int = None):
    """分组量化 int4 的 GEMM: scales 布局 [group][channel]。

    每输出通道的权重沿输入维切成 group 个小组, 每组一个 scale。
    (量化质量显著优于逐通道: 实测困惑度 135 -> 61, 同体积)
    """
    import numpy as np

    xa = np.ascontiguousarray(x, dtype=np.float32)
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    ya = np.zeros((rows, out_dim), dtype=np.float32)
    if isinstance(scales, np.ndarray):
        sa = np.ascontiguousarray(scales, dtype=np.float32)
    else:
        sa = np.ascontiguousarray(np.asarray(scales, dtype=np.float32),
                                  dtype=np.float32)
    lib = _load()
    if lib is not None and hasattr(lib, "acorn_gemm_i4_f32_group"):
        pb = np.frombuffer(packed, dtype=np.uint8)
        nt = _resolve_threads(nthreads, out_dim, rows)
        lib.acorn_gemm_i4_f32_group(
            ctypes.c_void_p(pb.ctypes.data),
            ctypes.c_void_p(sa.ctypes.data),
            ctypes.c_void_p(xa.ctypes.data),
            ctypes.c_void_p(ya.ctypes.data),
            ctypes.c_int32(in_dim), ctypes.c_int32(out_dim),
            ctypes.c_int32(rows), ctypes.c_int32(group),
            ctypes.c_int32(nt),
        )
        return ya
    # 回退: numpy 解量化(慢但正确)
    from .pack import dequantize_int4_blocks
    w = dequantize_int4_blocks(packed, scales, (in_dim, out_dim), group=group)
    return xa @ np.asarray(w, dtype=np.float32)


def gemm_i4_f32_sparse(packed: bytes, scales, idx_list, x, in_dim: int,
                       out_dim: int, rows: int = 1):
    """稀疏 int4 GEMM: 只算存活通道（nnz = len(idx_list)），其余输出 0。

    packed: 紧凑存储（仅存活通道, 顺序与 idx_list 一致）
    """
    import numpy as np

    xa = np.ascontiguousarray(x, dtype="float32")
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    ya = np.zeros((rows, out_dim), dtype="float32")
    sa = np.ascontiguousarray(scales, dtype="float32")
    idx = np.ascontiguousarray(idx_list, dtype="int32")
    nnz = len(idx)
    if nnz == 0:
        return ya
    lib = _load()
    if lib is not None and hasattr(lib, "acorn_gemm_i4_f32_sparse"):
        pb = np.frombuffer(packed, dtype=np.uint8)
        nt = _resolve_threads(None, nnz, rows)
        if nt > 1 and hasattr(lib, "acorn_gemm_i4_f32_sparse_mt"):
            lib.acorn_gemm_i4_f32_sparse_mt(
                ctypes.c_void_p(pb.ctypes.data), ctypes.c_void_p(sa.ctypes.data),
                ctypes.c_void_p(idx.ctypes.data), ctypes.c_void_p(xa.ctypes.data),
                ctypes.c_void_p(ya.ctypes.data),
                ctypes.c_int32(in_dim), ctypes.c_int32(out_dim),
                ctypes.c_int32(nnz), ctypes.c_int32(rows), ctypes.c_int32(nt),
            )
        else:
            lib.acorn_gemm_i4_f32_sparse(
                ctypes.c_void_p(pb.ctypes.data), ctypes.c_void_p(sa.ctypes.data),
                ctypes.c_void_p(idx.ctypes.data), ctypes.c_void_p(xa.ctypes.data),
                ctypes.c_void_p(ya.ctypes.data),
                ctypes.c_int32(in_dim), ctypes.c_int32(out_dim),
                ctypes.c_int32(nnz), ctypes.c_int32(rows), ctypes.c_int32(0),
            )
        return ya
    # 回退: 展开为稠密计算存活通道
    from ..pack import dequantize_int4_blocks
    w = np.asarray(dequantize_int4_blocks(packed, scales, (in_dim, nnz)))
    ya[:, idx] = xa @ w
    return ya


def gemm_i3_f32(packed: bytes, scales, x, in_dim: int, out_dim: int, rows: int = 1):
    """int3 权重的 GEMM（Y = X @ W^T）。"""
    import numpy as np

    xa = np.ascontiguousarray(x, dtype="float32")
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    ya = np.zeros((rows, out_dim), dtype=np.float32)
    sa = np.ascontiguousarray(scales, dtype="float32")
    lib = _load()
    if lib is not None and hasattr(lib, "acorn_gemm_i3_f32"):
        pb = np.frombuffer(packed, dtype=np.uint8)
        lib.acorn_gemm_i3_f32(
            ctypes.c_void_p(pb.ctypes.data), ctypes.c_void_p(sa.ctypes.data),
            ctypes.c_void_p(xa.ctypes.data), ctypes.c_void_p(ya.ctypes.data),
            ctypes.c_int32(in_dim), ctypes.c_int32(out_dim), ctypes.c_int32(rows),
            None, ctypes.c_int32(0),
        )
        return ya
    # 回退: numpy 解包
    from ..pack import dequantize_int3_blocks
    w = dequantize_int3_blocks(packed, scales, (in_dim, out_dim))
    return xa.astype("float64") @ w


def rms_norm_f32(x, w, eps: float = 1e-6):
    """融合 RMSNorm: y = x * rsqrt(mean(x^2)+eps) * w。

    rows=1 时是 decode 的热点（每层 2 次 x 32 层 = 64 次/token）。
    """
    import numpy as np

    xa = np.ascontiguousarray(x, dtype="float32")
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    wa = np.ascontiguousarray(w, dtype="float32")
    out = np.zeros_like(xa)
    lib = _load()
    if lib is not None and hasattr(lib, "acorn_rms_norm_f32"):
        lib.acorn_rms_norm_f32(
            ctypes.c_void_p(xa.ctypes.data),
            ctypes.c_void_p(wa.ctypes.data),
            ctypes.c_void_p(out.ctypes.data),
            ctypes.c_int32(xa.shape[0]), ctypes.c_int32(xa.shape[1]),
            ctypes.c_float(eps),
        )
        return out
    # 回退: numpy
    ms = (xa.astype("float32") ** 2).mean(axis=-1, keepdims=True)
    return (xa / np.sqrt(ms + eps) * wa).astype("float32")


def gather_i4_f32(packed: bytes, scales, indices, in_dim: int, out_dim: int):
    """按索引取嵌入行 -> (n, in_dim) fp32。

    无 NumPy 时走纯 Python 解包（功能一致，慢一些）。
    """
    try:
        import numpy as np
    except Exception:
        np = None
    if np is None:
        out = []
        for v in indices:
            v = int(v)
            if v < 0 or v >= out_dim:
                v = 0
            base = v * in_dim
            sc = scales[v]
            row = []
            for i in range(in_dim):
                byte = packed[(base + i) // 2]
                q = (byte & 0x0F) if (i % 2 == 0) else ((byte >> 4) & 0x0F)
                if q > 7:
                    q -= 16
                row.append(q * sc)
            out.append(row)
        return out

    idx = np.ascontiguousarray(indices, dtype=np.int32)
    out = np.zeros((len(idx), in_dim), dtype=np.float32)
    sa = np.ascontiguousarray(scales, dtype=np.float32)
    lib = _load()
    if lib is not None and hasattr(lib, "acorn_gather_i4_f32"):
        pb = np.frombuffer(packed, dtype=np.uint8)
        lib.acorn_gather_i4_f32(
            ctypes.c_void_p(pb.ctypes.data),
            ctypes.c_void_p(sa.ctypes.data),
            ctypes.c_void_p(idx.ctypes.data),
            ctypes.c_void_p(out.ctypes.data),
            ctypes.c_int32(in_dim), ctypes.c_int32(out_dim),
            ctypes.c_int32(len(idx)),
        )
        return out
    # 回退: numpy 解包
    q = np.frombuffer(packed, dtype=np.uint8)
    lo = (q & 0xF).astype(np.int16)
    hi = (q >> 4).astype(np.int16)
    lo = lo - 16 * (lo > 7)
    hi = hi - 16 * (hi > 7)
    vals = np.empty(2 * len(q), dtype=np.int16)
    vals[0::2], vals[1::2] = lo, hi
    sa2 = np.asarray(sa, dtype=np.float32)
    rows = []
    for v in idx:
        v = int(v)
        if v < 0 or v >= out_dim:
            v = 0
        rows.append(vals[v * in_dim:(v + 1) * in_dim].astype(np.float32) * sa2[v])
    return np.asarray(rows, dtype=np.float32)


def _resolve_threads(nthreads, out_dim, rows):
    """自适应线程数。

    decode(rows=1) 是带宽瓶颈 -> 线程越多越好，但：
      - 输出通道少时，线程同步开销占比过高（实测 1024 通道时 16 线程反而更慢）
      - prefill(rows>1) 计算量大，同样需要足够并行度
    经验阈值: 每个线程至少 256 个输出通道。

    线程数来源优先级: 显式参数 > eco 档位(set_threads 设的 override) > CPU 核数。
    （此前真实模型路径直接用 CPU 核数, eco 的静音档对它完全无效）
    """
    if nthreads is not None:
        return max(1, int(nthreads))
    n = _threads_override
    if not n or n <= 0:
        try:
            n = os.cpu_count() or 1
        except Exception:
            n = 1
    if out_dim < 256:
        return 1
    return max(1, min(n, out_dim // 256))


def _gemm_numpy(packed, scales, xa, in_dim, out_dim, rows, tile: int = 256):
    """NumPy 回退：按输出通道分块反量化，避免物化整个 fp 权重矩阵。"""
    import numpy as np

    q = np.frombuffer(packed, dtype=np.uint8)
    lo = (q & 0xF).astype(np.int16)
    hi = (q >> 4).astype(np.int16)
    lo = lo - 16 * (lo > 7)
    hi = hi - 16 * (hi > 7)
    vals = np.empty(2 * len(q), dtype=np.int16)
    vals[0::2], vals[1::2] = lo, hi

    sa = np.asarray(scales, dtype=np.float32)
    out = np.zeros((rows, out_dim), dtype=np.float32)
    for c0 in range(0, out_dim, tile):
        c1 = min(c0 + tile, out_dim)
        # 块布局: 第 j 通道的 in_dim 个权重连续 -> vals[j*in_dim : (j+1)*in_dim]
        w = vals[c0 * in_dim: c1 * in_dim].reshape(c1 - c0, in_dim)   # (cols, in)
        wb = (w.T * sa[c0:c1][None, :]).astype(np.float32)           # (in, cols)
        out[:, c0:c1] += xa @ wb
    return out
