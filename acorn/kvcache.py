"""
acorn.kvcache — KV Cache 存储后端
===================================
decode 的 KV 缓存按 token 量化存储，长上下文内存大幅下降:

  fp32 缓存 : 4 B/元素
  int8 缓存 : 1 B/元素 + 2 B/token scale  ≈ **¼ 内存**

写路径: 逐 token absmax 对称量化（scale = absmax/127）
读路径: 反量化为 fp32 参与 attention（每步全量反量化，计算换空间）

实测意义: Qwen2.5 (ctx=32768, KV=2×64) 的 24 层 KV:
  fp32 = 805 MB  ->  int8 ≈ 202 MB
"""
from __future__ import annotations

from . import _ops as ops

if ops.HAS_NUMPY:
    import numpy as _np


class Fp32Cache:
    """fp32 原始缓存（参考实现）。"""

    dtype = "fp32"

    def __init__(self, ctx: int, dim: int):
        self.arr = _np.zeros((ctx, dim), dtype="float32")
        self.dim = dim

    def write(self, pos: int, k):
        _np.copyto(self.arr[pos:pos + len(k)], k, casting="unsafe")

    def read(self, m: int):
        return self.arr[:m]

    def read_range(self, start: int, end: int):
        """读 [start, end) 区间的 KV —— 滑窗注意力只需窗口内的部分。"""
        return self.arr[start:end]

    def nbytes(self):
        return int(self.arr.nbytes)


class Int8RowCache:
    """int8 逐 token 量化缓存（absmax 对称，scale=fp16）。

    内存 = 1 B/元素 + 2 B/token（scale）≈ fp32 的 25.5%
    """

    dtype = "int8"

    def __init__(self, ctx: int, dim: int):
        self.q = _np.zeros((ctx, dim), dtype="int8")
        self.s = _np.zeros(ctx, dtype="float16")
        self.dim = dim

    def write(self, pos: int, k):
        n = len(k)
        s = _np.abs(k).max(axis=1, keepdims=True) / 127.0 + 1e-9
        q = _np.clip(_np.round(k / s), -127, 127).astype("int8")
        _np.copyto(self.q[pos:pos + n], q)
        _np.copyto(self.s[pos:pos + n], s[:, 0].astype("float16"))

    def read(self, m: int):
        # 反量化: (m, dim) fp32
        return self.q[:m].astype("float32") * \
            self.s[:m, None].astype("float32")

    def read_range(self, start: int, end: int):
        """读 [start, end) 区间(滑窗注意力用, 避免全量反量化)。"""
        return self.q[start:end].astype("float32") * \
            self.s[start:end, None].astype("float32")

    def nbytes(self):
        return int(self.q.nbytes + self.s.nbytes)


def make_cache(kind: str, ctx: int, dim: int):
    """按类型构造缓存。kind: "fp32" | "int8"。"""
    if kind == "int8":
        return Int8RowCache(ctx, dim)
    return Fp32Cache(ctx, dim)
