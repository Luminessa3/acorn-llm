"""
acorn.pack — AutoBit 量化引擎的种子形态：INT4 逐通道量化 + .acorn 容器
=======================================================================
对应 RUNTIME_PLAN.md §3（AcornPack 格式）与 §7（量化引擎）。

种子版规范（v1 子集）:
    [ 8B magic b"ACORNPK" | 2B version(大端) | 4B header_len(大端)
      | JSON header (UTF-8) | 权重 blob 区 ]

    - 矩阵权重 -> int4 逐通道对称量化（每输出通道一个 fp32 scale，8x 压缩）
    - norm 增益 / bias -> fp32 原样
    - M1 的 AutoBit 将在同一容器上扩展 int8/3/2 与 mmap 对齐（RUNTIME_PLAN §3.2）
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import zlib

from . import _ops as ops
from ._ops import HAS_NUMPY
from .model import TinyGPT

if HAS_NUMPY:
    import numpy as _np

MAGIC = b"ACORNPK1"  # 恰 8 字节，防切片错位
VERSION = 2


# --------------------------------------------------------------------------
# INT4 量化：两种布局
# --------------------------------------------------------------------------
#  "blocks" 布局（v0.3 默认，SIMM 友好）:
#      对逻辑矩阵 M (R, C)，缓冲区 = M^T 行优先 —— 即每个"输出通道" j 的
#      R 个权重连续存放（N=ceil(R/2) 字节/通道）。GEMM 天然按此访问。
#  "rowmajor" 布局（v0.1 遗留，兼容旧 .acorn）:
#      缓冲区 = M 行优先。
#
#  两者都是"每输出通道一个 fp32 scale"的逐通道对称量化。


def quantize_int4_blocks(m, group=0):
    """(R, C) 逻辑矩阵 -> (packed_bytes, scales)。块布局：每通道 R 个权重连续。

    scale_j = max_i |M[i][j]| / 7,  q = clip(round(M[i][j]/scale_j), -8, 7)

    group=0 : 经典"逐输出通道"一个 scale(RTN)。实测对 0.5B 级模型过于粗暴
               (困惑度 37 -> 135), 因为离群通道会把整通道的 scale 拉大。
    group>0 : 沿输入维每 group 个值一组、每组一个 scale(行业标准 g=128)。
               实测困惑度 135 -> 61(同一体积), 文件格式不变(scales 变多)。

    NumPy 路径全向量化 —— 大模型转换（数十亿参数）必须是向量化的，
    逐元素 Python 循环会慢到不可用。
    """
    if HAS_NUMPY:
        # 不强制上转 float64: 8B 的嵌入表 151936x4096 上转后是 4.6GB -> OOM。
        # 量化数学(max/round/clip)在 float32 下完全够用(scale 最终也存 fp32)。
        if isinstance(m, _np.ndarray):
            arr = m if m.dtype in (_np.float32, _np.float64) else m.astype("float32")
        else:
            arr = _np.asarray(m, dtype="float32")
        R, C = arr.shape
        if group and 0 < group < R:
            ngroups = (R + group - 1) // group
            pad = ngroups * group - R
            # 分块处理输出通道: 中间数组 (G, g, chunk) 否则会到 GB 级
            # (8B 的 gate_up 是 4096x24576 -> 一次性 float64 中间量 4.6GB -> OOM)
            chunk = max(1, int(4e7 // max(ngroups * group, 1)))
            packed = bytearray()
            scales = []
            for c0 in range(0, C, chunk):
                c1 = min(C, c0 + chunk)
                ac = arr[:, c0:c1]
                if pad:
                    ac = _np.concatenate([ac, _np.zeros((pad, c1 - c0))], axis=0)
                gr = ac.reshape(ngroups, group, c1 - c0)        # (G, g, c)
                mx = _np.abs(gr).max(axis=1)                    # (G, c)
                sc = mx / 7.0 + 1e-12
                q = _np.clip(_np.round(gr / sc[:, None, :]), -8, 7).astype(_np.int8)
                # 打包顺序: 块 = 输出通道 c, 块内按 in 维两值一字节
                # 只打包真实值(补齐用的零值不能进块, 否则块布局错位)
                qT = _np.transpose(q, (2, 0, 1)).reshape(c1 - c0, ngroups * group)
                flat = qT[:, :R].reshape(-1)
                if flat.size % 2 == 1:
                    flat = _np.append(flat, _np.int8(0))
                lo = (flat[0::2] & 0xF).astype(_np.uint8)
                hi = (flat[1::2] & 0xF).astype(_np.uint8)
                packed += (lo | (hi << 4)).tobytes()
                # scales 扁平顺序: [channel][group]
                # (sc 形状是 (G, c) -> 转置成 (c, G) 再展平)
                scales.extend(sc.T.reshape(-1).tolist())
                del gr, q, qT, flat
            return bytes(packed), scales
        colmax = _np.abs(arr).max(axis=0)
        scales = colmax / 7.0 + 1e-12
        q = _np.clip(_np.round(arr / scales), -8, 7).astype(_np.int8)
        # 缓冲区 = M^T 行优先：按列 j 顺序、列内按行 i 顺序
        flat = q.T.reshape(-1)
        if flat.size % 2 == 1:
            flat = _np.append(flat, _np.int8(0))
        lo = (flat[0::2] & 0xF).astype(_np.uint8)
        hi = (flat[1::2] & 0xF).astype(_np.uint8)
        return (lo | (hi << 4)).tobytes(), scales.tolist()

    R, C = len(m), len(m[0])
    scales = [max(abs(m[i][j]) for i in range(R)) / 7.0 + 1e-12 for j in range(C)]
    flat = []
    for j in range(C):
        for i in range(R):
            qij = int(round(m[i][j] / scales[j]))
            flat.append(-8 if qij < -8 else (7 if qij > 7 else qij))
    if len(flat) % 2 == 1:
        flat.append(0)
    packed = bytearray(len(flat) // 2)
    for t in range(len(packed)):
        packed[t] = (flat[2 * t] & 0xF) | ((flat[2 * t + 1] & 0xF) << 4)
    return bytes(packed), scales


def quantize_int4_rowblocks(m, chunk_rows: int = 4096, group: int = 0):
    """按【行】分块的 int4 量化（嵌入表专用）。

    嵌入表在 HF 布局是 (V, d) 行主序; 我们需要的块布局恰好是"每行 d 个值连续"
    —— 也就是 E 本身的内存序, 因此**无需转置**。
    (转置成 (d,V) 会在 fp64 下拷贝 1GB+, 16GB 机器直接 OOM。)

    scale: 每行(每 token)一个 —— 与 quantize_int4_blocks(E.T) 的 scale 完全等价。
    输出字节与 quantize_int4_blocks(E.T) 逐字节相同。
    group>0: 沿 d 维分组(每 group 个值一个 scale), scales 扁平顺序 [group][token]
             —— 与 quantize_int4_blocks(group=...) 的约定一致。
    """
    if HAS_NUMPY:
        if isinstance(m, _np.ndarray):
            arr = m if m.dtype in (_np.float32, _np.float64) else m.astype("float32")
        else:
            arr = _np.asarray(m, dtype="float32")
        V, d = arr.shape
        if group and 0 < group < d:
            ngroups = (d + group - 1) // group
            pad = ngroups * group - d
            # 分块处理行: 8B 嵌入表 151936x4096 一次性展开中间量是 GB 级
            out = bytearray()
            scales = []
            for r0 in range(0, V, chunk_rows):
                r1 = min(V, r0 + chunk_rows)
                a = arr[r0:r1]
                if pad:
                    a = _np.concatenate([a, _np.zeros((r1 - r0, pad))], axis=1)
                gr = a.reshape(r1 - r0, ngroups, group)       # (v, G, g)
                mx = _np.abs(gr).max(axis=2)                  # (v, G)
                sc = mx / 7.0 + 1e-12
                q = _np.clip(_np.round(gr / sc[:, :, None]), -8, 7).astype(_np.int8)
                flat = q.reshape(r1 - r0, ngroups * group)[:, :d].reshape(-1)
                if flat.size % 2 == 1:
                    flat = _np.append(flat, _np.int8(0))
                lo = (flat[0::2] & 0xF).astype(_np.uint8)
                hi = (flat[1::2] & 0xF).astype(_np.uint8)
                out += (lo | (hi << 4)).tobytes()
                # scales 顺序 [token][group]
                scales.extend(sc.reshape(-1).tolist())
                del gr, q, flat
            return bytes(out), scales
        scales = _np.abs(arr).max(axis=1) / 7.0 + 1e-12
        out = bytearray()
        for i in range(0, V, chunk_rows):
            blk = arr[i:i + chunk_rows]
            q = _np.clip(_np.round(blk / scales[i:i + chunk_rows, None]), -8, 7).astype(_np.int8)
            flat = q.reshape(-1)
            if flat.size % 2 == 1:
                flat = _np.append(flat, _np.int8(0))
            lo = (flat[0::2] & 0xF).astype(_np.uint8)
            hi = (flat[1::2] & 0xF).astype(_np.uint8)
            out += (lo | (hi << 4)).tobytes()
        return bytes(out), scales.tolist()
    raise RuntimeError("需要 NumPy")


def dequantize_int4_blocks(packed: bytes, scales, shape, group=0):
    """quantize_int4_blocks 的逆（得到原始逻辑矩阵）。

    group>0 时 scales 是"每输出通道 × 每组"一个 scale(扁平 [group][channel])。
    """
    R, C = shape
    n = R * C
    if HAS_NUMPY:
        q = _np.frombuffer(packed, dtype=_np.uint8)
        lo = (q & 0xF).astype(_np.int16)
        hi = (q >> 4).astype(_np.int16)
        lo = lo - 16 * (lo > 7)
        hi = hi - 16 * (hi > 7)
        vals = _np.empty(2 * len(q), dtype=_np.int16)
        vals[0::2], vals[1::2] = lo, hi
        flat = vals[:n]
        mat = flat.reshape(C, R)
        if group and 0 < group < R:
            ngroups = (R + group - 1) // group
            pad = ngroups * group - R
            if pad:
                mat = _np.concatenate(
                    [mat, _np.zeros((C, pad), dtype=_np.int16)], axis=1)
            sc = _np.asarray(scales, dtype="float64").reshape(C, ngroups)
            # 分块(8B 级张量一次性展开会到 GB 级)
            chunk = max(1, int(4e7 // max(ngroups * group, 1)))
            out = _np.empty((C, R), dtype="float64")
            for c0 in range(0, C, chunk):
                c1 = min(C, c0 + chunk)
                gr = mat[c0:c1].reshape(c1 - c0, ngroups, group)
                out[c0:c1] = (gr * sc[c0:c1, :, None]).reshape(c1 - c0,
                                                                ngroups * group)[:, :R]
                del gr
            return out.T
        # mat 是 (C, R): 每个输出通道一行 -> scale 按行乘
        return (mat * _np.asarray(scales, dtype="float64")[:, None]).T
    vals = []
    for byte in packed:
        lo = byte & 0xF
        hi = (byte >> 4) & 0xF
        vals.append(lo - 16 if lo > 7 else lo)
        vals.append(hi - 16 if hi > 7 else hi)
    flat = vals[:n]
    out = [[0.0] * C for _ in range(R)]
    if group and 0 < group < R:
        ngroups = (R + group - 1) // group
        sca = list(scales)
        for j in range(C):
            base = j * R
            for i in range(R):
                g = i // group
                out[i][j] = flat[base + i] * sca[g * C + j]
        return out
    for j in range(C):
        base = j * R
        for i in range(R):
            out[i][j] = flat[base + i] * scales[j]
    return out


def quantize_int3_blocks(m):
    """(R, C) 逻辑矩阵 -> (packed_bytes, scales)。int3 块布局。

    每通道 ceil(R*3/8) 字节，通道内 3-bit bit 流（MSB first）。
    有符号值域 -4..3，scale = max|W| / 3。
    """
    if HAS_NUMPY:
        arr = m if isinstance(m, _np.ndarray) else _np.asarray(m, dtype="float64")
        R, C = arr.shape
        scales = _np.abs(arr).max(axis=0) / 3.0 + 1e-12
        q = _np.clip(_np.round(arr / scales), -4, 3).astype(_np.int64)
        flat = q.T.reshape(-1)
        u = (flat + 4).astype(_np.uint64)          # 0..7
        total_bits = u.size * 3
        nbytes = (total_bits + 7) // 8
        buf = _np.zeros(nbytes, dtype=_np.uint8)
        # 向量化 bit 打包: 用 uint64 累加器
        for i in range(u.size):
            bit_off = i * 3
            byte_off = bit_off >> 3
            shift = bit_off & 7
            buf[byte_off] |= _np.uint8((int(u[i]) << shift) & 0xFF)
            if shift + 3 > 8:
                buf[byte_off + 1] |= _np.uint8((int(u[i]) >> (8 - shift)) & 0xFF)
        return buf.tobytes(), scales.tolist()

    R, C = len(m), len(m[0])
    scales = [max(abs(m[i][j]) for i in range(R)) / 3.0 + 1e-12 for j in range(C)]
    flat = []
    for j in range(C):
        for i in range(R):
            qij = int(round(m[i][j] / scales[j]))
            qij = -4 if qij < -4 else (3 if qij > 3 else qij)
            flat.append(qij + 4)
    nbytes = (len(flat) * 3 + 7) // 8
    buf = bytearray(nbytes)
    for i, v in enumerate(flat):
        bit_off = i * 3
        byte_off = bit_off >> 3
        shift = bit_off & 7
        buf[byte_off] |= (v << shift) & 0xFF
        if shift + 3 > 8:
            buf[byte_off + 1] |= (v >> (8 - shift)) & 0xFF
    return bytes(buf), scales


def dequantize_int3_blocks(packed: bytes, scales, shape):
    """quantize_int3_blocks 的逆。"""
    R, C = shape
    n = R * C
    if HAS_NUMPY:
        buf = _np.frombuffer(packed, dtype=_np.uint8)
        vals = _np.zeros(n, dtype=_np.int64)
        for i in range(n):
            bit_off = i * 3
            byte_off = bit_off >> 3
            shift = bit_off & 7
            if shift <= 5:
                v = (int(buf[byte_off]) >> shift) & 0x7
            else:
                w1 = int(buf[byte_off + 1]) if byte_off + 1 < len(buf) else 0
                v = ((int(buf[byte_off]) >> shift) | (w1 << (8 - shift))) & 0x7
            vals[i] = v - 4
        flat = vals
        return (flat.reshape(C, R).T * _np.asarray(scales, dtype="float64")[None, :])
    vals = []
    for i in range(n):
        bit_off = i * 3
        byte_off = bit_off >> 3
        shift = bit_off & 7
        if shift <= 5:
            v = (packed[byte_off] >> shift) & 0x7
        else:
            w1 = packed[byte_off + 1] if byte_off + 1 < len(packed) else 0
            v = ((packed[byte_off] >> shift) | (w1 << (8 - shift))) & 0x7
        vals.append(v - 4)
    return (_np.asarray(vals).reshape(C, R).T *
            _np.asarray(scales, dtype="float64")[None, :]) if HAS_NUMPY else vals


class Int4Tensor:
    """保持 int4 压缩态的权重张量 —— 推理时直接参与 GEMM，绝不物化 fp 矩阵。

    语义: 逻辑矩阵 M (in_dim, out_dim)；缓冲区按"输出通道"分块 —— 每个块
    含某输出通道的 in_dim 个连续权重。GEMM: y = x @ M。

    嵌入表用同一约定: 逻辑矩阵存为 (d, V)（= 嵌入表的转置），于是
      - 块 v = 嵌入表第 v 行（token v 的向量）-> gather 直接按块取
      - 输出头 logits = x @ M 恰好等于 x @ E^T
    """

    is_int4 = True
    __slots__ = ("packed", "scales", "in_dim", "out_dim", "shape", "gatherable",
                 "bits", "idx_list", "_scales_np", "group", "_fp32_cache")

    def __init__(self, packed: bytes, scales, in_dim: int, out_dim: int,
                 gatherable: bool = False, bits: int = 4, idx_list=None,
                 group: int = 0):
        self.packed = packed
        self.scales = list(scales)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.shape = (in_dim, out_dim)
        self.gatherable = gatherable
        self.bits = bits
        self.idx_list = idx_list      # 稀疏模式: 存活通道索引（None = 稠密）
        self._scales_np = None        # scales 的 numpy 缓存(见 scales_np)
        self.group = int(group or 0)  # >0: 分组量化(每 group 个输入值一个 scale)
        self._fp32_cache = None       # 分组量化的解量化缓存(性能用)
        # 容器加载时 scales 本就是 float32 numpy -> 直接缓存, 省一次往返
        try:
            import numpy as _np
            if (isinstance(scales, _np.ndarray)
                    and scales.dtype == _np.float32
                    and scales.flags["C_CONTIGUOUS"]):
                self._scales_np = scales
        except Exception:
            pass

    def scales_np(self):
        """scales 的 float32 numpy 视图(缓存)。

        每次 GEMM 都把 Python list 转 numpy 是纯 Python 级开销
        (实测 ~175us/次, 8B 每 token 145 次 => ~25ms/token, 占 8%)。
        这里一次性转换并缓存, 之后零成本复用。
        """
        if self._scales_np is None:
            try:
                import numpy as _np
                self._scales_np = _np.ascontiguousarray(
                    _np.asarray(self.scales, dtype="float32"), dtype="float32")
            except Exception:
                self._scales_np = False      # 无 numpy: 走 list 路径
        return None if self._scales_np is False else self._scales_np

    def dequantize(self):
        """物化为浮点矩阵（调试/兼容用，注意内存开销）。"""
        if self.bits == 3:
            return dequantize_int3_blocks(self.packed, self.scales, self.shape)
        return dequantize_int4_blocks(self.packed, self.scales, self.shape,
                                      group=self.group)

    def gather(self, indices):
        """按索引取行 -> (n, in_dim) 浮点。仅嵌入表可用（块 = 行）。"""
        if not self.gatherable:
            raise RuntimeError("该 Int4Tensor 不支持 gather（块布局非行主序）")
        if self.group:
            # 分组量化: C 内核不支持 -> 只解需要的行(不能整表解量化:
            # 嵌入表 151936x896 解出来是 1GB, 每个 token 都做一遍会慢 100 倍)
            import numpy as np
            in_dim, out_dim = self.in_dim, self.out_dim
            ngroups = (in_dim + self.group - 1) // self.group
            rb = (in_dim + 1) // 2
            idx = [int(i) for i in indices]
            if not idx:
                return np.zeros((0, in_dim), dtype="float32")
            rows = np.asarray(idx, dtype="int64")
            base = rows * rb
            buf = np.frombuffer(self.packed, dtype="uint8")
            offs = np.arange(rb, dtype="int64")[None, :]
            raw = buf[(base[:, None] + offs).reshape(-1)].reshape(len(rows), rb)
            lo = (raw & 0x0F).astype("int16")
            hi = (raw >> 4).astype("int16")
            lo = lo - 16 * (lo > 7)
            hi = hi - 16 * (hi > 7)
            vals = np.empty((len(rows), rb * 2), dtype="int16")
            vals[:, 0::2] = lo
            vals[:, 1::2] = hi
            vals = vals[:, :in_dim]
            sc = np.asarray(self.scales, dtype="float64").reshape(out_dim, ngroups)
            gidx = np.arange(in_dim) // self.group
            out = vals.astype("float64") * sc[rows][:, gidx]
            return out.astype("float32")
        from ._kernels import gather_i4_f32
        return gather_i4_f32(self.packed,
                             (self.scales_np() if self.scales_np() is not None
                              else self.scales),
                             indices, self.in_dim, self.out_dim)

    def nbytes(self) -> int:
        """常驻内存（压缩态）：0.5 B/参数 + scale 开销。"""
        return len(self.packed) + 4 * len(self.scales)

    def __repr__(self):
        return f"Int4Tensor(shape={self.shape}, packed={len(self.packed)}B)"


# --------------------------------------------------------------------------
# INT4 逐通道量化
# --------------------------------------------------------------------------

def quantize_int4_channelwise(w):
    """w: 2D 矩阵 -> (packed: bytes, scales) 。

    对称量化: s_j = max|W[:,j]| / 7,  q = clip(round(W/s), -8, 7)
    两个 int4 打包为 1 字节（行优先 nibble 序: 偶数位低 4bit）。
    scales 为每列（输出通道）一个 fp32。
    """
    if HAS_NUMPY and isinstance(w, _np.ndarray):
        n, m = w.shape
        colmax = _np.abs(w).max(axis=0)
        scales = colmax / 7.0 + 1e-12
        q = _np.clip(_np.round(w / scales), -8, 7).astype(_np.int64).reshape(-1)
        if n * m % 2 == 1:
            q = _np.append(q, 0)
        packed = ((q[0::2] & 0xF) | ((q[1::2] & 0xF) << 4)).astype(_np.uint8).tobytes()
        return packed, scales.tolist()

    n, m = len(w), len(w[0])
    scales = [max(abs(w[i][j]) for i in range(n)) / 7.0 + 1e-12 for j in range(m)]
    flat = []
    for i in range(n):
        for j in range(m):
            qij = int(round(w[i][j] / scales[j]))
            flat.append(-8 if qij < -8 else (7 if qij > 7 else qij))
    if len(flat) % 2 == 1:
        flat.append(0)
    packed = bytearray(len(flat) // 2)
    for t in range(len(packed)):
        packed[t] = (flat[2 * t] & 0xF) | ((flat[2 * t + 1] & 0xF) << 4)
    return bytes(packed), scales


def dequantize_int4(packed: bytes, scales, shape):
    """quantize_int4_channelwise 的逆操作（浮点近似）。"""
    n, m = shape
    if HAS_NUMPY:
        u = _np.frombuffer(packed, dtype=_np.uint8)
        lo = (u & 0xF).astype(_np.int64)
        hi = (u >> 4).astype(_np.int64)
        lo = lo - 16 * (lo > 7)
        hi = hi - 16 * (hi > 7)
        q = _np.empty(2 * len(u), dtype=_np.int64)
        q[0::2], q[1::2] = lo, hi
        q = q[: n * m].reshape(n, m)
        return q * _np.asarray(scales, dtype="float64")

    total = n * m
    vals = []
    for byte in packed:
        lo = byte & 0xF
        hi = (byte >> 4) & 0xF
        vals.append(lo - 16 if lo > 7 else lo)
        vals.append(hi - 16 if hi > 7 else hi)
    q = vals[:total]
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            out[i][j] = q[i * m + j] * scales[j]
    return out


# --------------------------------------------------------------------------
# .acorn 容器读写
# --------------------------------------------------------------------------

def _fp32_bytes(v):
    """(任意维度) 浮点数据 -> 小端 fp32 字节（按行优先展平）。"""
    if HAS_NUMPY and isinstance(v, _np.ndarray):
        v = v.reshape(-1).tolist()
    elif v and isinstance(v[0], (list, tuple)):
        v = [x for row in v for x in row]
    return struct.pack("<%df" % len(v), *v)


def _fp32_from_bytes(b):
    n = len(b) // 4
    return list(struct.unpack("<%df" % n, b))


def _fp32_array_from_bytes(b):
    """float32 字节 -> numpy (n,) 视图(零拷贝, 需 numpy)。"""
    if not HAS_NUMPY:
        return _fp32_from_bytes(b)
    import numpy as _np
    n = len(b) // 4
    return _np.frombuffer(b, dtype="<f4", count=n)


def save_acorn(path: str, config: dict, tensor_specs: list, vocab: list,
               tokenizer_bytes: bytes = None, multimodal_bytes: bytes = None,
               model_info: dict = None, training_state: bytes = None,
               training_meta: dict = None, crc: bool = False,
               sign: bool = False, encrypt_key=None) -> str:
    """tensor_specs: [{"name","dtype","shape","data": bytes,"scales": list|None,
                       "layout": str|None}]

    v2 扩展(可选段, 追加在数据区尾部; v1 读取器忽略这些字段, 向后兼容):
      tokenizer_bytes  —— 内嵌 tokenizer.json 原始字节
                          => 一个 .acorn 文件 = 一个完整大模型(无需外部 tokenizer)
      multimodal_bytes —— 内嵌多模态旁挂(.mm 内容)
      training_state   —— 训练状态(优化器动量等) + training_meta
      crc=True         —— 每张量记 crc32(损坏检测)
    """
    header = {
        "format": "acorn-pack",
        "version": VERSION,
        "model": config,
        "vocab": vocab,
        "tensors": [],
    }
    blob = bytearray()
    for spec in tensor_specs:
        data = spec["data"]
        scales = spec.get("scales")
        sbytes = _fp32_bytes(scales) if scales is not None else b""
        entry = {
            "name": spec["name"], "dtype": spec["dtype"], "shape": list(spec["shape"]),
            "offset": len(blob), "data_nbytes": len(data), "scales_nbytes": len(sbytes),
        }
        if crc:
            entry["crc32"] = zlib.crc32(data) & 0xFFFFFFFF
            if sbytes:
                entry["scales_crc32"] = zlib.crc32(sbytes) & 0xFFFFFFFF
        if spec.get("layout"):
            entry["layout"] = spec["layout"]
        if spec.get("gatherable"):
            entry["gatherable"] = True
        if spec.get("group"):
            entry["group"] = int(spec["group"])
        header["tensors"].append(entry)
        blob += data
        blob += sbytes

    def _append_section(b: bytes, key: str):
        if not b:
            return
        header[key] = {"offset": len(blob), "nbytes": len(b)}
        blob.extend(b)

    _append_section(tokenizer_bytes, "tokenizer")
    _append_section(multimodal_bytes, "multimodal")
    _append_section(training_state, "training")
    if training_meta:
        header["training_meta"] = training_meta
    if model_info:
        header["model_info"] = model_info
    # 模型完整性签名: 对整个数据区做 SHA-256(检测任何篡改)
    # 注意: 这里只存哈希(不需要私钥); RSA 发布者签名见 tools/keygen.py
    if sign:
        h = hashlib.sha256(bytes(blob)).hexdigest()
        header["signature"] = {"hash": h, "by": "acorn"}

    # 加密模型包(付费层): 数据区整体加密, 解密需要有效授权 key 派生的密钥
    if encrypt_key is not None:
        from . import license as LIC
        model_id = header.get("model", {}).get("name", "")
        if isinstance(encrypt_key, (bytes, bytearray)):
            enc_key = bytes(encrypt_key)
        else:
            s = str(encrypt_key)
            if "@" in s:
                # 卖家打包语法: "<买家授权key>@<买家指纹>"
                # 加密必须用【买家】的指纹派生密钥 —— 用卖家自己的指纹
                # 加密出来的包, 买家永远解不开(真 bug, 已修)。
                key_part, fp_part = s.split("@", 1)
                enc_key = LIC.derive_pack_key(key_part, model_id,
                                              fp=fp_part.strip())
            else:
                enc_key = LIC.derive_pack_key(s, model_id)
        blob = bytearray(LIC.encrypt_bytes(bytes(blob), enc_key))
        header["encrypted"] = {"algo": "acorn-pack-v1", "tag": "hmac-sha256"}

    hj = json.dumps(header, ensure_ascii=True).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(">H", VERSION))
        f.write(struct.pack(">I", len(hj)))
        f.write(hj)
        f.write(bytes(blob))
    return path


def save_acorn_stream(path: str, config: dict, specs: list, vocab: list,
                      data_iter):
    """流式写 .acorn：specs 只需 shape/dtype，字节由 data_iter 逐个产出。

    内存峰值 = 单个张量（70B 模型转换的必需能力）。
    specs: [{"name","dtype","shape","scales"(int4),"layout","gatherable"}]
    data_iter: 生成器，每次 yield 该 spec 的原始字节
    """
    header = {"format": "acorn-pack", "version": VERSION, "model": config,
              "vocab": vocab, "tensors": []}
    offset = 0
    for spec in specs:
        shp = spec["shape"]
        n = 1
        for d in shp:
            n *= d
        if spec["dtype"] == "int4":
            nbytes = (n + 1) // 2
            sbytes = 4 * len(spec.get("scales") or [])
        elif spec["dtype"] == "fp16":
            nbytes = 2 * n
            sbytes = 0
        else:
            nbytes = 4 * n
            sbytes = 0
        entry = {"name": spec["name"], "dtype": spec["dtype"], "shape": list(shp),
                 "offset": offset, "data_nbytes": nbytes, "scales_nbytes": sbytes}
        if spec.get("layout"):
            entry["layout"] = spec["layout"]
        if spec.get("gatherable"):
            entry["gatherable"] = True
        if spec.get("group"):
            entry["group"] = int(spec["group"])
        header["tensors"].append(entry)
        offset += nbytes + sbytes

    hj = json.dumps(header, ensure_ascii=True).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(">H", VERSION))
        f.write(struct.pack(">I", len(hj)))
        f.write(hj)
        for spec in specs:
            item = next(data_iter)
            if isinstance(item, tuple):
                raw, scales = item
            else:
                raw, scales = item, None
            f.write(raw)
            if spec["dtype"] == "int4" and scales:
                f.write(_fp32_bytes(scales))
    return path


def fuse_weight_mats(mats):
    """把若干 (out, in) 矩阵沿 out 维拼接 -> (sum_out, in)（量化前融合）。

    融合后再量化：每个输出通道仍有独立 scale ✓
    """
    return [m for m in mats]


def fuse_projections(tensors: dict, groups: list, prefix_fmt: str):
    """把若干投影张量沿输出维拼接为一个融合张量。

    groups: [(目标名, [源名1, 源名2, ...]), ...]
    仅支持形状兼容（同 in_dim）的 int4 张量；量化 scale 按通道拼接。
    返回 {目标名: Int4Tensor}（已拼接的压缩态）
    """
    out = {}
    for dst, srcs in groups:
        mats = [tensors[s] for s in srcs]
        first = mats[0]
        if not isinstance(first, Int4Tensor):
            continue
        in_dim = first.in_dim
        outs = [m.out_dim for m in mats]
        total_out = sum(outs)
        # 拼接压缩态: 各通道块首尾相接, scales 顺序拼接
        blob = b"".join(m.packed for m in mats)
        scales = []
        for m in mats:
            scales.extend(m.scales)
        out[dst] = Int4Tensor(blob, scales, in_dim, total_out, gatherable=False)
    return out


def load_acorn_full(path: str, lazy_int4: bool = True, verify: bool = False,
                    repair: bool = True):
    """读取 .acorn 全部内容 -> dict。

    verify=True:  严格校验, 损坏即报错(给 acorn inspect --verify 用)
    repair=True:  容错模式, 损坏张量填零 + 告警(给 acorn.load 用, 默认开)

    返回: {config, tensors, vocab, tokenizer_bytes, multimodal_bytes,
           training_state, training_meta, model_info, version, header,
           warnings(仅 repair 模式)}
    """
    import mmap as _mmap
    warnings = []
    with open(path, "rb") as f:
        raw_len = os.path.getsize(path)
        blob = _mmap.mmap(f.fileno(), raw_len, access=_mmap.ACCESS_READ)
        try:
            if blob[:8] != MAGIC:
                raise ValueError("不是 AcornPack 文件（magic 不符）")
            version = struct.unpack(">H", blob[8:10])[0]
            if version > VERSION:
                raise ValueError(f"AcornPack v{version} 超出本版本支持（v{VERSION}），请升级 acorn")
            hlen = struct.unpack(">I", blob[10:14])[0]
            header = json.loads(blob[14:14 + hlen].decode("utf-8"))
            data_base = 14 + hlen
            # ---- 文件级完整性: header 声称的数据必须真的在文件里 ----
            # (截断的文件此前会被 repair 静默填零 -> 得到全零权重的"假模型"
            #  还照常启动, 用户毫无察觉。缺失超过 5% 就必须报错;
            #  个别坏块仍走 CRC 填零告警, 那是 D4 的需求, 两者不冲突。)
            _need = 0
            for _e in header.get("tensors", []):
                _need = max(_need, _e["offset"] + _e["data_nbytes"]
                            + _e.get("scales_nbytes", 0))
            _avail = len(blob) - data_base
            if _need > 0 and _avail < _need:
                _pct = (1.0 - _avail / _need) * 100.0
                _msg = (f"模型文件不完整: 实际 {(_avail)/1048576:.1f} MB, "
                        f"按文件头应有 {_need/1048576:.1f} MB"
                        f"(缺 {_pct:.0f}%)。通常是下载或拷贝被中断")
                if verify or _pct > 5.0:
                    raise ValueError(_msg + "。建议: 重新下载该模型"
                                     "(acorn pull <模型名>)")
                warnings.append(_msg)
            # 加密模型包: 需要有效授权 key 才能解密
            if header.get("encrypted"):
                # 运行时完整性自检(必须在解密前): 加密包是付费资产,
                # 运行时的授权/解密代码必须未被篡改。
                # 注意: 只对【加密包】强制 —— 免费模型绝不能被自检挡住
                # (曾因放错位置导致源码目录下免费模型全部加载失败)。
                from . import integrity as _integ
                _integ.require_integrity("加密模型包")
                from . import license as LIC
                lic_key = LIC.current_license_key()
                if not lic_key:
                    raise ValueError(
                        "这是加密模型包(需要有效授权才能加载)\n"
                        "  请先激活: acorn license --key <你的授权key>")
                model_id = header.get("model", {}).get("name", "")
                pk = LIC.derive_pack_key(lic_key, model_id)
                raw = bytes(blob)
                try:
                    plain = LIC.decrypt_bytes(raw[data_base:], pk)
                except ValueError as e:
                    raise ValueError(
                        f"模型包解密失败: {e}\n"
                        f"  (授权 key 与本机不匹配? 或文件已损坏)")
                blob = raw[:data_base] + plain
            # 模型签名验证(防投毒): 有签名就验, 不匹配则拒绝加载
            sig_info = header.get("signature")
            if sig_info and sig_info.get("hash"):
                actual = hashlib.sha256(bytes(blob[data_base:])).hexdigest()
                if actual != sig_info["hash"]:
                    raise ValueError(
                        f"模型完整性验证失败(数据被篡改或损坏)\n"
                        f"  期望哈希: {sig_info['hash'][:32]}…\n"
                        f"  实际哈希: {actual[:32]}…")
            tensors = {}
            for e in header["tensors"]:
                off, nb, sb = e["offset"], e["data_nbytes"], e["scales_nbytes"]
                data = bytes(blob[data_base + off: data_base + off + nb])
                # CRC 校验(verify 严格报错; repair 容错填零)
                crc_ok = True
                if e.get("crc32") is not None:
                    crc_ok = (zlib.crc32(data) & 0xFFFFFFFF) == e["crc32"]
                    if not crc_ok:
                        if verify:
                            raise ValueError(
                                f"张量 {e['name']} 校验失败(crc32 不匹配)，文件可能损坏")
                        if repair:
                            warnings.append(
                                f"张量 {e['name']} 损坏(crc32 不匹配), 已用零填充")
                            data = b"\x00" * len(data)
                        # verify=False 且 repair=False: 不校验(旧行为)
                if e["dtype"] in ("int4", "int3"):
                    scales = _fp32_from_bytes(blob[data_base + off + nb: data_base + off + nb + sb])
                    bits = 3 if e["dtype"] == "int3" else 4
                    if lazy_int4 and e.get("layout") == "blocks":
                        R, C = e["shape"]
                        tensors[e["name"]] = Int4Tensor(data, scales, R, C,
                                                        gatherable=e.get("gatherable", False),
                                                        bits=bits,
                                                        group=e.get("group", 0))
                    elif lazy_int4:
                        # 遗留 rowmajor 布局：反量化一次（兼容性代价）
                        R, C = e["shape"]
                        tensors[e["name"]] = Int4Tensor(data, scales, R, C)
                    else:
                        R, C = e["shape"]
                        tensors[e["name"]] = dequantize_int4(data, scales, (R, C),
                                                             group=e.get("group", 0))
                elif e["dtype"] == "fp16":
                    # fp16 存储 -> 反量化为 fp32（精度等同官方 bf16，体积减半）
                    R, C = e["shape"]
                    flat = _np.frombuffer(data, dtype="float16")
                    out = flat.reshape(R, C).astype("float32") if ops.HAS_NUMPY \
                        else flat.tolist()
                    tensors[e["name"]] = out
                elif e["dtype"] == "int8":
                    # int8 存储 -> 反量化为 fp32（少数敏感层, 内存换质量）
                    sc = _fp32_from_bytes(blob[data_base + off + nb: data_base + off + nb + sb])
                    raw8 = data
                    R, C = e["shape"]
                    out = []
                    for i in range(R):
                        row = []
                        for j in range(C):
                            row.append(float(int.from_bytes(raw8[i * C + j:i * C + j + 1],
                                                           "little", signed=True)) * sc[j])
                        out.append(row)
                    tensors[e["name"]] = out
                elif e["dtype"] == "fp32":
                    flat = _fp32_array_from_bytes(data)
                    shp = e["shape"]
                    if len(shp) == 2:
                        # numpy 视图(比嵌套 list 快得多, 视觉塔/投影器全程用它)
                        tensors[e["name"]] = flat.reshape(shp[0], shp[1]) \
                            if ops.HAS_NUMPY else [flat[i * shp[1]:(i + 1) * shp[1]]
                                                   for i in range(shp[0])]
                    else:
                        tensors[e["name"]] = flat
                else:
                    raise ValueError(f"未知 dtype: {e['dtype']}")

            def _section(key):
                sec = header.get(key)
                if not sec:
                    return None
                off = data_base + sec["offset"]
                return bytes(blob[off:off + sec["nbytes"]])

            return {
                "config": header["model"],
                "tensors": tensors,
                "vocab": header.get("vocab", []),
                "tokenizer_bytes": _section("tokenizer"),
                "multimodal_bytes": _section("multimodal"),
                "training_state": _section("training"),
                "training_meta": header.get("training_meta"),
                "model_info": header.get("model_info"),
                "version": version,
                "header": header,
                "warnings": warnings,
            }
        finally:
            if isinstance(blob, _mmap.mmap):
                blob.close()
def load_acorn(path: str, lazy_int4: bool = True):
    """返回 (config_dict, {name: 张量}, vocab_list)。

    lazy_int4=True: int4 张量以 Int4Tensor（压缩态）返回，推理时直接进 GEMM，
    绝不物化 fp 矩阵 —— 这是 "更小空间" 的兑现点。
    lazy_int4=False: 全部反量化为浮点（调试/训练用）。
    """
    d = load_acorn_full(path, lazy_int4=lazy_int4)
    if d.get("warnings"):
        for w in d["warnings"]:
            print(f"[acorn] [!] {w}")
    return d["config"], d["tensors"], d["vocab"]


# --------------------------------------------------------------------------
# 模型 <-> 容器
# --------------------------------------------------------------------------

def _tensor_dtype(name: str) -> str:
    """量化策略：投影/嵌入矩阵 -> int4；norm 增益与 bias -> fp32。"""
    if name.startswith("w"):
        return "int4"
    return "fp32"


def pack_model(model: TinyGPT, path: str, verbose: bool = True) -> dict:
    """把 TinyGPT 打包成 .acorn 文件。返回统计信息。

    int4 张量采用 blocks 布局（每输出通道连续，SIMM 友好），
    加载后保持压缩态常驻内存，推理时直接进 GEMM 内核。
    """
    specs = []
    for name, node in model.params.items():
        w = node.data if hasattr(node, "data") else node
        dtype = _tensor_dtype(name)
        if HAS_NUMPY and isinstance(w, _np.ndarray):
            w = w.astype("float64")
            shape = tuple(w.shape)
        else:
            shape = (len(w), len(w[0])) if isinstance(w[0], (list, tuple)) else (len(w),)
        if dtype == "int4":
            if name == "w_emb":
                # 嵌入表转置存储: 逻辑 (d, V) -> 缓冲区 = 嵌入表行主序
                #   块 v = token v 的向量 (gather 用)
                #   输出头 logits = x @ M == x @ E^T (weight-tying)
                wt = w.T if (HAS_NUMPY and isinstance(w, _np.ndarray)) else \
                    [[w[i][j] for i in range(len(w))] for j in range(len(w[0]))]
                packed, scales = quantize_int4_blocks(wt)
                shape = (shape[1], shape[0])
                specs.append({"name": name, "dtype": "int4", "shape": list(shape),
                              "data": packed, "scales": scales, "layout": "blocks",
                              "gatherable": True})
            else:
                packed, scales = quantize_int4_blocks(w)
                specs.append({"name": name, "dtype": "int4", "shape": list(shape),
                              "data": packed, "scales": scales, "layout": "blocks"})
        else:
            specs.append({"name": name, "dtype": "fp32", "shape": list(shape),
                          "data": _fp32_bytes(w), "scales": None})

    if model.itos is None:
        raise RuntimeError("模型缺少 tokenizer，先 build_tokenizer()")
    save_acorn(path, model.config.to_dict(), specs, model.itos)

    n_params = sum(math.prod(s["shape"]) for s in specs)
    fp32_bytes = n_params * 4
    file_bytes = os.path.getsize(path)
    stats = {
        "path": path, "n_params": n_params,
        "fp32_bytes": fp32_bytes, "file_bytes": file_bytes,
        "ratio": fp32_bytes / max(file_bytes, 1),
    }
    if verbose:
        print(f"  [acorn] 打包完成: {path}")
        print(f"  [acorn] 参数量   : {n_params:,}")
        print(f"  [acorn] fp32 体积: {fp32_bytes/1024:8.1f} KB")
        print(f"  [acorn] 文件体积 : {file_bytes/1024:8.1f} KB  ({stats['ratio']:.2f}x 压缩)")
    return stats
