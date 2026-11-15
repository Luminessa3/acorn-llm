"""
acorn.safetensors — 零依赖 safetensors 读写
============================================
safetensors 格式（HuggingFace 标准，2024 起生态事实标准）:

    [ 8 bytes: u64 little-endian header 长度 N ]
    [ N bytes: JSON header ]
    [ 数据区: 各张量按 data_offsets 相对定位 ]

本模块不依赖 safetensors 库，也不依赖 NumPy（NumPy 仅作加速路径），
保证 Acorn 的"零依赖核心"承诺 —— 转换真实模型不需要额外装包。
"""
from __future__ import annotations

import json
import struct

try:
    import numpy as _np

    HAS_NUMPY = True
except Exception:  # pragma: no cover
    _np = None
    HAS_NUMPY = False

# safetensors dtype -> (numpy dtype, 每元素字节数)
DTYPES = {
    "F64": ("float64", 8),
    "F32": ("float32", 4),
    "F16": ("float16", 2),
    "BF16": (None, 2),          # numpy 无原生 bf16，需手动转换
    "I64": ("int64", 8),
    "I32": ("int32", 4),
    "I16": ("int16", 2),
    "I8": ("int8", 1),
    "U8": ("uint8", 1),
    "BOOL": ("bool", 1),
}


class SafeTensorsError(Exception):
    pass


# --------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------

def read_header(path):
    """返回 (header_dict, data_offset)。"""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise SafeTensorsError("文件过短，不是 safetensors")
        n = struct.unpack("<Q", raw_len)[0]
        if n <= 0 or n > 100 * 1024 * 1024:
            raise SafeTensorsError(f"header 长度非法: {n}")
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n


def list_tensors(path):
    """列出张量名 -> {dtype, shape}（不读数据，秒级）。"""
    header, _ = read_header(path)
    return {k: {"dtype": v["dtype"], "shape": v["shape"]}
            for k, v in header.items() if k != "__metadata__"}


def read_tensor(path, name, header=None, data_offset=None):
    """读取单个张量 -> numpy 数组（无 NumPy 时返回嵌套 list）。"""
    if header is None:
        header, data_offset = read_header(path)
    if name not in header:
        raise SafeTensorsError(f"张量不存在: {name}")
    info = header[name]
    dtype, esize = DTYPES[info["dtype"]]
    start, end = info["data_offsets"]
    nbytes = end - start
    with open(path, "rb") as f:
        f.seek(data_offset + start)
        buf = f.read(nbytes)
    if not HAS_NUMPY:
        return _decode_scalar(buf, info["dtype"], info["shape"])
    if dtype is None:      # BF16
        arr = _np.frombuffer(buf, dtype=_np.uint16).astype(_np.uint32) << 16
        return arr.view(_np.float32).reshape(info["shape"])
    arr = _np.frombuffer(buf, dtype=_np.dtype(dtype))
    return arr.reshape(info["shape"])


def read_all(path):
    """读取全部张量 -> {name: ndarray}。"""
    header, data_offset = read_header(path)
    out = {}
    for name in header:
        if name == "__metadata__":
            continue
        out[name] = read_tensor(path, name, header, data_offset)
    return out


def _decode_scalar(buf, dtype, shape):
    """纯 Python 解码（无 NumPy 时的回退）。"""
    _, esize = DTYPES[dtype]
    fmt = {"F64": "d", "F32": "f", "F16": "e", "I64": "q", "I32": "i",
           "I16": "h", "I8": "b", "U8": "B", "BOOL": "?"}[dtype]
    count = len(buf) // esize
    vals = list(struct.unpack("<%d%s" % (count, fmt), buf[:count * esize]))
    # 还原形状
    def reshape(flat, dims):
        if len(dims) <= 1:
            return flat
        step = 1
        for d in dims[1:]:
            step *= d
        return [reshape(flat[i * step:(i + 1) * step], dims[1:])
                for i in range(dims[0])]
    return reshape(vals, shape)


# --------------------------------------------------------------------------
# 写入（测试夹具 / 转换器输出）
# --------------------------------------------------------------------------

def write_safetensors(path, tensors, metadata=None):
    """tensors: {name: ndarray 或嵌套 list}。写出 safetensors 文件。"""
    if not HAS_NUMPY:
        raise SafeTensorsError("写入需要 NumPy")
    header = {}
    blob = bytearray()
    for name, t in tensors.items():
        arr = t if isinstance(t, _np.ndarray) else _np.asarray(t)
        if arr.dtype == _np.float32:
            st = "F32"
        elif arr.dtype == _np.float16:
            st = "F16"
        elif arr.dtype == _np.int64:
            st = "I64"
        elif arr.dtype == _np.int32:
            st = "I32"
        elif arr.dtype == _np.uint8:
            st = "U8"
        elif arr.dtype == _np.int8:
            st = "I8"
        else:
            arr = arr.astype(_np.float32)
            st = "F32"
        raw = arr.tobytes()
        header[name] = {
            "dtype": st,
            "shape": list(arr.shape),
            "data_offsets": [len(blob), len(blob) + len(raw)],
        }
        blob += raw
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(bytes(blob))
    return path


def get_metadata(path):
    header, _ = read_header(path)
    return header.get("__metadata__", {})
