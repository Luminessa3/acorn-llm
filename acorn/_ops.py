"""
acorn._ops — 零依赖张量算子层 (L1 可插拔内核后端)
====================================================
对应 RUNTIME_PLAN.md §2 的 L1 层：统一算子接口。
有 NumPy 时自动走向量化实现（约快 50x），否则回退纯 Python，
两种路径数值一致 —— 这是 "零依赖核心" 承诺的物理基础。

数据约定:
  - 矩阵: list[list[float]] 或 numpy 2D (float64)
  - 向量: list[float] 或 numpy 1D
  - 所有函数返回新对象（除显式命名的 in-place 函数）
  - duck-typing: NumPy 存在时任何 list 输入自动转换，混合调用安全
"""
from __future__ import annotations

import math
import os
import random

try:
    import numpy as _np

    HAS_NUMPY = True
except Exception:  # pragma: no cover - numpy 不存在时静默回退
    _np = None
    HAS_NUMPY = False


def _np_in(*arrays):
    """NumPy 路径入口防御：list -> ndarray（已是 ndarray 则零成本）。"""
    return tuple(_np.asarray(a) if not isinstance(a, _np.ndarray) else a for a in arrays)


# --------------------------------------------------------------------------
# 创建 / 形状
# --------------------------------------------------------------------------

def zeros(rows: int, cols: int):
    if HAS_NUMPY:
        return _np.zeros((rows, cols))
    return [[0.0] * cols for _ in range(rows)]


def zeros_vec(n: int):
    if HAS_NUMPY:
        return _np.zeros(n)
    return [0.0] * n


def asarray_f32(a):
    """转成 fp32 numpy（无 numpy 时返回原值）。"""
    if HAS_NUMPY:
        if isinstance(a, _np.ndarray):
            return a if a.dtype == _np.float32 else a.astype("float32")
        return _np.asarray(a, dtype="float32")
    return a


def scalar(v):
    """取标量值（loss 节点 -> float）。"""
    if HAS_NUMPY and isinstance(v, _np.ndarray):
        return float(v.reshape(-1)[0])
    if isinstance(v, (list, tuple)):
        return float(v[0][0]) if v and isinstance(v[0], (list, tuple)) else float(v[0])
    return float(v)


def shape(a):
    if HAS_NUMPY and isinstance(a, _np.ndarray):
        return tuple(a.shape)
    if hasattr(a, "shape") and isinstance(getattr(a, "shape"), tuple):
        return a.shape
    if a and isinstance(a[0], (list, tuple)):
        return len(a), len(a[0])
    return (len(a),)


def numel(a):
    s = shape(a)
    out = 1
    for x in s:
        out *= x
    return out


# --------------------------------------------------------------------------
# 线性代数
# --------------------------------------------------------------------------

def matmul(a, b):
    """2D x 2D 矩阵乘。

    b 为 Int4Tensor（压缩态权重）时走原生内核：直接在线解包 + SIMD 点积，
    绝不物化反量化矩阵 —— 内存占用保持 0.5 B/参数。
    """
    if getattr(b, "is_int4", False):
        return _matmul_int4(a, b)
    if HAS_NUMPY:
        a, b = _np_in(a, b)
        return a @ b
    n, k, m = len(a), len(a[0]), len(b[0])
    bt = transpose(b)
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        ai, oi = a[i], out[i]
        for j in range(m):
            bj = bt[j]
            s = 0.0
            for t in range(k):
                s += ai[t] * bj[t]
            oi[j] = s
    return out


# 内核阈值: 元素数低于此值时 NumPy 更快（小矩阵 ctypes 调用开销占主导）
KERNEL_MIN_ELEMS = 1 << 15          # 32768
KERNEL_MIN_ELEMS_MT = 1 << 18       # 多线程时需要更大的矩阵才划算


# 分组量化的解量化缓存(带内存预算; 超预算整体清空, 保证不吃光内存)
_GROUP_CACHE = {}
_GROUP_CACHE_BYTES = 0
GROUP_CACHE_MAX = int(os.environ.get("ACORN_GROUP_CACHE_MB", "1024")) * 1024 * 1024


def _group_dequant(b):
    """分组 int4 张量 -> fp32 矩阵(带预算缓存)。"""
    global _GROUP_CACHE_BYTES
    key = id(b)
    ent = _GROUP_CACHE.get(key)
    if ent is not None:
        return ent[0]
    w = b.dequantize()
    try:
        nb = int(w.nbytes)
    except Exception:
        nb = 0
    if nb and nb <= GROUP_CACHE_MAX:
        if _GROUP_CACHE_BYTES + nb > GROUP_CACHE_MAX:
            _GROUP_CACHE.clear()
            _GROUP_CACHE_BYTES = 0
        _GROUP_CACHE[key] = (w, nb)
        _GROUP_CACHE_BYTES += nb
    return w


def _matmul_int4(a, b):
    """a (rows, in_dim) @ b（Int4Tensor: in_dim x out_dim，块布局压缩态）。

    稀疏张量（带 idx_list）走稀疏内核（跳过零通道）。
    """
    from ._kernels import gemm_i4_f32, gemm_i4_f32_sparse
    from . import _kernels as _K

    if HAS_NUMPY:
        arr = a if isinstance(a, _np.ndarray) else _np.asarray(a, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rows = arr.shape[0]
        elems = b.in_dim * b.out_dim
        if getattr(b, "group", 0):
            # 分组量化(g=128): 走专用 C 内核(不解量化、不吃额外内存)
            from ._kernels import gemm_i4_f32_group
            sc = b.scales_np() if hasattr(b, "scales_np") else b.scales
            return gemm_i4_f32_group(b.packed, sc, arr, b.in_dim, b.out_dim,
                                     rows, group=b.group)
        # scales 用缓存的 numpy 视图(避免每层每 token 把 Python list 转 numpy:
        # 实测 ~175us/次, 8B 每 token 145 次 => ~25ms/token)
        sc = b.scales_np() if hasattr(b, "scales_np") else b.scales
        if getattr(b, "idx_list", None) is not None:
            # 稀疏: 紧凑存储 + 存活通道索引
            return gemm_i4_f32_sparse(b.packed, sc, b.idx_list, arr,
                                      b.in_dim, b.out_dim, rows)
        if elems >= KERNEL_MIN_ELEMS:
            # int8 激活整数点积路径(llama.cpp 同款技术): 需构建期自检通过
            # 且显式开启(ACORN_ACTQ=1) —— 激活 int8 量化带来 ~1e-3 相对偏差
            if (os.environ.get("ACORN_ACTQ") == "1"
                    and getattr(_K, "actq_available", lambda: False)()):
                try:
                    return _K.gemm_i4_f32_actq(b.packed, sc, arr,
                                                b.in_dim, b.out_dim, rows)
                except Exception:
                    pass
            return gemm_i4_f32(b.packed, sc, arr, b.in_dim, b.out_dim, rows)
        # 小矩阵: 反量化后走 BLAS
        w = b.dequantize()
        return arr.astype("float64") @ _np.asarray(w, dtype="float64")
    # 纯 Python 回退：逐通道解包点积
    rows = [a] if (a and not isinstance(a[0], (list, tuple))) else a
    out = []
    for row in rows:
        vals = []
        for o in range(b.out_dim):
            base = o * b.in_dim
            acc = 0.0
            for i in range(b.in_dim):
                byte = b.packed[(base + i) // 2]
                q = (byte & 0xF) if (i % 2 == 0) else ((byte >> 4) & 0x0F)
                if q > 7:
                    q -= 16
                acc += q * row[i]
            vals.append(acc * b.scales[o])
        out.append(vals)
    return out


def transpose(a):
    if HAS_NUMPY:
        (a,) = _np_in(a)
        return a.T.copy()
    return [list(col) for col in zip(*a)]


# --------------------------------------------------------------------------
# 逐元素 / 广播
# --------------------------------------------------------------------------

def _is2d(a):
    return a and isinstance(a[0], (list, tuple))


def add(a, b):
    if HAS_NUMPY:
        a, b = _np_in(a, b)
        return a + b
    if _is2d(a):
        return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    if HAS_NUMPY:
        a, b = _np_in(a, b)
        return a - b
    if _is2d(a):
        return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]
    return [x - y for x, y in zip(a, b)]


def emul(a, b):
    """逐元素乘（1D/2D 同形）。"""
    if HAS_NUMPY:
        a, b = _np_in(a, b)
        return a * b
    if _is2d(a):
        return [[x * y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]
    return [x * y for x, y in zip(a, b)]


def scale(a, s: float):
    if HAS_NUMPY:
        (a,) = _np_in(a)
        return a * s
    if _is2d(a):
        return [[x * s for x in row] for row in a]
    return [x * s for x in a]


def add_row(m, v):
    """(n,d) 矩阵每行加上 (d,) 向量（bias）。"""
    if HAS_NUMPY:
        m, v = _np_in(m, v)
        return m + v
    return [[x + y for x, y in zip(row, v)] for row in m]


def sum_rows(m):
    """按行求和 -> (d,) 列和。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        return m.sum(axis=0)
    d = len(m[0])
    out = [0.0] * d
    for row in m:
        for j in range(d):
            out[j] += row[j]
    return out


def row_sum_axis1(m):
    """每行求和 -> (n,)。softmax 反传用。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        return m.sum(axis=1)
    return [sum(row) for row in m]


def emul_1d(a, b):
    if HAS_NUMPY:
        a, b = _np_in(a, b)
        return a * b
    return [x * y for x, y in zip(a, b)]


def scale_1d(a, s: float):
    if HAS_NUMPY:
        (a,) = _np_in(a)
        return a * s
    return [x * s for x in a]


def sqrt_e(a):
    """逐元素 sqrt（1D/2D）。"""
    if HAS_NUMPY:
        (a,) = _np_in(a)
        return _np.sqrt(a)
    if a and isinstance(a[0], (list, tuple)):
        return [[math.sqrt(x) for x in row] for row in a]
    return [math.sqrt(x) for x in a]


def div_e(a, b):
    """逐元素相除（同形）。"""
    if HAS_NUMPY:
        a, b = _np_in(a, b)
        return a / b
    if a and isinstance(a[0], (list, tuple)):
        return [[x / y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]
    return [x / y for x, y in zip(a, b)]


def add_scalar_e(a, s: float):
    """逐元素加标量。"""
    if HAS_NUMPY:
        (a,) = _np_in(a)
        return a + s
    if a and isinstance(a[0], (list, tuple)):
        return [[x + s for x in row] for row in a]
    return [x + s for x in a]


# --------------------------------------------------------------------------
# 归一化 / 激活
# --------------------------------------------------------------------------

def row_meansq(m):
    """每行均方值 -> (n,)。RMSNorm 前半段。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        return (m * m).mean(axis=1)
    out = []
    inv = 1.0 / len(m[0])
    for row in m:
        s = 0.0
        for x in row:
            s += x * x
        out.append(s * inv)
    return out


def rsqrt(v, eps: float = 1e-5):
    """1/sqrt(v+eps)，逐元素（1D）。"""
    if HAS_NUMPY:
        (v,) = _np_in(v)
        return 1.0 / _np.sqrt(v + eps)
    return [1.0 / math.sqrt(x + eps) for x in v]


def broadcast_row(v, n: int):
    """(d,) -> (n,d)。每列一个值（gamma 广播）。"""
    if HAS_NUMPY:
        (v,) = _np_in(v)
        return _np.broadcast_to(v, (n, len(v))).copy()
    return [list(v) for _ in range(n)]


def broadcast_col(v, ncols: int):
    """(n,) -> (n,ncols)。每行一个值（rstd 等逐行标量广播）。"""
    if HAS_NUMPY:
        (v,) = _np_in(v)
        return _np.broadcast_to(v[:, None], (len(v), ncols)).copy()
    return [[x] * ncols for x in v]


def softmax_rows(m):
    if HAS_NUMPY:
        (m,) = _np_in(m)
        z = m - m.max(axis=1, keepdims=True)
        e = _np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    out = []
    for row in m:
        mx = max(row)
        ex = [math.exp(x - mx) for x in row]
        s = sum(ex)
        out.append([x / s for x in ex])
    return out


def causal_mask(m):
    """复制并置上三角(j>i)为 -1e9，实现因果注意力。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        out = m.copy()
        n = out.shape[0]
        idx = _np.triu_indices(n, k=1)
        out[idx] = -1e9
        return out
    n = len(m)
    d = len(m[0])
    out = []
    for i in range(n):
        row = list(m[i])
        for j in range(i + 1, d):
            row[j] = -1e9
        out.append(row)
    return out


def mask_grad_like(m):
    """causal_mask 的梯度形状：下三角为 1、上三角为 0。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        return _np.tril(_np.ones_like(m))
    n = len(m)
    d = len(m[0])
    return [[1.0 if j <= i else 0.0 for j in range(d)] for i in range(n)]


_GELU_C = 0.7978845608028654  # sqrt(2/pi)
_GELU_A = 0.044715


def gelu(m):
    """tanh 近似 GELU，逐元素。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        u = _GELU_C * (m + _GELU_A * m * m * m)
        return 0.5 * m * (1.0 + _np.tanh(u))
    out = []
    for row in m:
        orow = []
        for x in row:
            u = _GELU_C * (x + _GELU_A * x * x * x)
            orow.append(0.5 * x * (1.0 + math.tanh(u)))
        out.append(orow)
    return out


def gelu_grad(m):
    """d gelu / d x，逐元素。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        u = _GELU_C * (m + _GELU_A * m * m * m)
        t = _np.tanh(u)
        du = _GELU_C * (1.0 + 3.0 * _GELU_A * m * m)
        return 0.5 * (1.0 + t) + 0.5 * m * (1.0 - t * t) * du
    out = []
    for row in m:
        orow = []
        for x in row:
            u = _GELU_C * (x + _GELU_A * x * x * x)
            t = math.tanh(u)
            du = _GELU_C * (1.0 + 3.0 * _GELU_A * x * x)
            orow.append(0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du)
        out.append(orow)
    return out


# --------------------------------------------------------------------------
# 行操作（embedding / 拼接）
# --------------------------------------------------------------------------

def index_rows(m, idx):
    """按索引取行：embedding 查表。idx 为 list[int]。

    m 为 gatherable 的 Int4Tensor（嵌入表压缩态）时走内核 gather，
    绝不物化整张嵌入矩阵。
    """
    if getattr(m, "gatherable", False):
        return m.gather(list(idx))
    if HAS_NUMPY:
        (m,) = _np_in(m)
        return m[list(idx)]
    return [list(m[i]) for i in idx]


def scatter_rows(nrows: int, idx, g):
    """index_rows 的转置：把行梯度 g 累加到 (nrows,d) 的对应行。"""
    if HAS_NUMPY:
        (g,) = _np_in(g)
        out = _np.zeros((nrows, g.shape[1]))
        _np.add.at(out, list(idx), g)
        return out
    d = len(g[0])
    out = [[0.0] * d for _ in range(nrows)]
    for i, row in zip(idx, g):
        target = out[i]
        for j in range(d):
            target[j] += row[j]
    return out


def slice_cols(m, start: int, width: int):
    """列切片: m (n,C) -> (n,width)。"""
    if HAS_NUMPY:
        m = m if isinstance(m, _np.ndarray) else _np.asarray(m)
        return m[:, start:start + width].copy()
    return [row[start:start + width] for row in m]


def add_cols(full, g, start: int):
    """把 g 放到 full 的第 start 列起(列切片 vjp 用)。"""
    if HAS_NUMPY:
        full = full if isinstance(full, _np.ndarray) else _np.asarray(full)
        g = g if isinstance(g, _np.ndarray) else _np.asarray(g)
        full[:, start:start + g.shape[1]] = g
        return full
    out = [list(r) for r in full]
    for i, row in enumerate(g):
        for j, v in enumerate(row):
            out[i][start + j] = v
    return out


def concat_cols(mats):
    """横向拼接 [(n,hd), ...] -> (n, sum_hd)。多头注意力输出合并。"""
    if HAS_NUMPY:
        mats = _np_in(*mats)
        return _np.concatenate(mats, axis=1)
    return [
        [x for m in mats_row for x in m]
        for mats_row in zip(*mats)
    ]


def slice_cols(m, start: int, width: int):
    """取列切片 [start, start+width)。concat_cols 的转置用。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        return m[:, start:start + width]
    return [list(row[start:start + width]) for row in m]


# --------------------------------------------------------------------------
# 采样 / 杂项
# --------------------------------------------------------------------------

def argmax_1d(v):
    if HAS_NUMPY:
        (v,) = _np_in(v)
        return int(v.argmax())
    best, bi = v[0], 0
    for i, x in enumerate(v):
        if x > best:
            best, bi = x, i
    return bi


def sample_topk(logits_1d, temperature: float, top_k: int, rng: random.Random,
                top_p: float = None):
    """温度缩放 -> top-k 截断 -> (可选) top-p 核采样 -> 重归一化。返回 token id。

    top-p: 在 top-k 候选内按概率降序累积，只保留累计质量达到 top_p 的
    最小集合（至少 1 个），再按剩余分布采样。
    """
    if HAS_NUMPY:
        v = _np.asarray(logits_1d, dtype="float64")
    else:
        v = list(logits_1d)
    if temperature <= 1e-3:  # 近似 greedy
        return argmax_1d(v)
    inv_t = 1.0 / temperature
    if HAS_NUMPY:
        scaled = v * inv_t
        k = min(top_k, len(v))
        part = _np.argpartition(scaled, -k)[-k:]
        part = part[_np.argsort(scaled[part])[::-1]]     # 概率降序
        probs = _np.exp(scaled[part] - scaled[part].max())
        probs = probs / probs.sum()
        if top_p is not None and top_p < 1.0:
            cum = _np.cumsum(probs)
            keep = int(_np.searchsorted(cum, top_p) + 1)
            keep = max(1, min(keep, len(part)))
            probs = probs[:keep] / probs[:keep].sum()
            part = part[:keep]
        pick = rng.choices(range(len(probs)), weights=probs.tolist(), k=1)[0]
        return int(part[pick])
    # 纯 Python 路径
    scaled = [x * inv_t for x in v]
    order = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)
    top = order[: min(top_k, len(order))]
    mx = max(scaled[i] for i in top)
    ex = [math.exp(scaled[i] - mx) for i in top]
    s = sum(ex)
    probs = [x / s for x in ex]
    if top_p is not None and top_p < 1.0:
        cum, keep = 0.0, 1
        for i, p in enumerate(probs):
            cum += p
            keep = i + 1
            if cum >= top_p:
                break
        probs = probs[:keep]
        s = sum(probs)
        probs = [x / s for x in probs]
        top = top[:keep]
    return top[rng.choices(range(len(top)), weights=probs, k=1)[0]]


def copy_data(a):
    if HAS_NUMPY and isinstance(a, _np.ndarray):
        return a.copy()
    if a and isinstance(a[0], (list, tuple)):
        return [list(row) for row in a]
    return list(a)


def zeros_like_data(a):
    if HAS_NUMPY and isinstance(a, _np.ndarray):
        return _np.zeros_like(a)
    if a and isinstance(a[0], (list, tuple)):
        return [[0.0] * len(a[0]) for _ in range(len(a))]
    return [0.0] * len(a)


# --------------------------------------------------------------------------

def iadd(a, b):
    """in-place: a += b（优化器用）。类型以 a 为准。"""
    if HAS_NUMPY and isinstance(a, _np.ndarray):
        a += b
        return a
    if a and isinstance(a[0], (list, tuple)):
        for i in range(len(a)):
            ra, rb = a[i], b[i]
            for j in range(len(ra)):
                ra[j] += rb[j]
        return a
    for i in range(len(a)):
        a[i] += b[i]
    return a


def imul_scalar(a, s: float):
    """in-place: a *= s。"""
    if HAS_NUMPY and isinstance(a, _np.ndarray):
        a *= s
        return a
    if a and isinstance(a[0], (list, tuple)):
        for row in a:
            for j in range(len(row)):
                row[j] *= s
        return a
    for i in range(len(a)):
        a[i] *= s
    return a


# --------------------------------------------------------------------------
# 初始化
# --------------------------------------------------------------------------

def randn(rows: int, cols: int, rng: random.Random, scale: float = 1.0):
    """正态分布初始化（Box-Muller）。"""
    if HAS_NUMPY:
        gen = _np.random.default_rng(rng.randrange(2**32))
        return gen.standard_normal((rows, cols)) * scale
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        for j in range(cols):
            u1 = max(rng.random(), 1e-12)
            u2 = rng.random()
            z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            out[i][j] = z * scale
    return out


# --------------------------------------------------------------------------
# RoPE 旋转位置编码 (v0.2)
# --------------------------------------------------------------------------

def rope_apply(x, positions, head_dim: int, inverse: bool = False,
               style: str = "interleaved"):
    """对 (n, head_dim) 的每行按绝对位置旋转。

    style:
      "interleaved": 相邻维度配对 (2i, 2i+1) —— GPT-J / TinyGPT 语义
          x'[2i]   = c*x[2i] - s*x[2i+1]
          x'[2i+1] = s*x[2i] + c*x[2i+1]
      "half": 前后半配对 (i, i+half) —— LLaMA / HF transformers 语义
          x'[i]      = c*x[i] - s*x[i+half]
          x'[i+half] = s*x[i] + c*x[i+half]

    inverse: sin 取负 —— 旋转是正交变换，backward = 逆旋转。
    """
    if HAS_NUMPY:
        x = x if isinstance(x, _np.ndarray) else _np.asarray(x)
        n = x.shape[0]
        half = head_dim // 2
        inv_freq = 10000.0 ** (-2.0 * _np.arange(half) / head_dim)
        ang = _np.asarray(positions, dtype="float64")[:, None] * inv_freq[None, :]
        cos = _np.cos(ang)
        sin = _np.sin(ang)
        if inverse:
            sin = -sin
        if style == "half":
            a = x[:, :half]
            b = x[:, half:]
            out = _np.empty_like(x)
            out[:, :half] = a * cos - b * sin
            out[:, half:] = b * cos + a * sin
            return out
        e = x.reshape(n, half, 2)
        a, b = e[..., 0], e[..., 1]
        out = _np.empty_like(x).reshape(n, half, 2)
        out[..., 0] = a * cos - b * sin
        out[..., 1] = a * sin + b * cos
        return out.reshape(x.shape)

    half = head_dim // 2
    out = []
    for row, m in zip(x, positions):
        orow = [0.0] * head_dim
        for i in range(half):
            ang = m * (10000.0 ** (-2.0 * i / head_dim))
            c, s = math.cos(ang), math.sin(ang)
            if inverse:
                s = -s
            if style == "half":
                a, b = row[i], row[i + half]
                orow[i] = a * c - b * s
                orow[i + half] = b * c + a * s
            else:
                a, b = row[2 * i], row[2 * i + 1]
                orow[2 * i] = a * c - b * s
                orow[2 * i + 1] = a * s + b * c
        out.append(orow)
    return out


def silu(m):
    """SiLU / swish: x * sigmoid(x)。逐元素。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        return m / (1.0 + _np.exp(-m))
    out = []
    for row in m:
        orow = []
        for v in row:
            s = 1.0 / (1.0 + math.exp(-v)) if v > -30 else 0.0
            orow.append(v * s)
        out.append(orow)
    return out


def silu_grad(m):
    """SiLU 导数: s * (1 + x * (1 - s))，s = sigmoid(x)。"""
    if HAS_NUMPY:
        (m,) = _np_in(m)
        s = 1.0 / (1.0 + _np.exp(-m))
        return s * (1.0 + m * (1.0 - s))
    out = []
    for row in m:
        orow = []
        for v in row:
            s = 1.0 / (1.0 + math.exp(-v)) if v > -30 else 0.0
            orow.append(s * (1.0 + v * (1.0 - s)))
        out.append(orow)
    return out


def block_causal(n: int, pos_start: int, m: int):
    """块因果 mask: (n, m)。query i 的绝对位置是 pos_start+i，
    只允许注意 key j <= pos_start+i（0 放行 / -1e9 屏蔽）。

    n==1 时全放行（增量 decode 天然因果）；pos_start==0 且 n==m 时
    退化为标准因果 mask（prefill）。
    """
    if HAS_NUMPY:
        j = _np.arange(m)[None, :]
        i_abs = _np.arange(n)[:, None] + pos_start
        return _np.where(j > i_abs, -1e9, 0.0)
    return [
        [0.0 if j <= pos_start + i else -1e9 for j in range(m)]
        for i in range(n)
    ]


def sq_sum(a) -> float:
    """所有元素平方和（全局梯度范数用）。"""
    if HAS_NUMPY:
        a = a if isinstance(a, _np.ndarray) else _np.asarray(a)
        return float((a.astype("float64") ** 2).sum())
    if a and isinstance(a[0], (list, tuple)):
        return float(sum(x * x for row in a for x in row))
    return float(sum(x * x for x in a))
