"""
acorn.stream — 层流式加载 (Layer Streaming)
===========================================
理念（RUNTIME_PLAN §5）：模型文件常驻磁盘，内存里只保留**正在计算的层**。

  常驻内存 = 层窗口大小 × 单层大小  （与模型总大小解耦）

本模块提供:
  - AcornPack 的按层索引（容器已记录每个张量的偏移）
  - 惰性层读取: 只把当前需要的层读进内存，用完即释放
  - 层窗口调度（双缓冲预取：计算第 i 层时预取第 i+1 层）

适用场景: 内存 < 模型大小的设备（如 4GB 内存跑 7B）
"""
from __future__ import annotations

import json
import os
import struct

from . import _ops as ops
from .pack import (Int4Tensor, MAGIC, dequantize_int4_blocks,
                   dequantize_int3_blocks, _fp32_bytes, _fp32_from_bytes)

if ops.HAS_NUMPY:
    import numpy as _np


class LayerStore:
    """按层惰性读取 .acorn 文件。

    只在内存中保留少数层；其余层保持在磁盘（页缓存由 OS 管理）。
    """

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            raw = f.read(14)                       # magic(8) + version(2) + hlen(4)
            if raw[:8] != MAGIC:
                raise ValueError("不是 AcornPack 文件")
            n = struct.unpack(">I", raw[10:14])[0]
            self.header = json.loads(f.read(n).decode("utf-8"))
            self.data_offset = 8 + 2 + 4 + n
        self._f = None
        self._cache = {}          # name -> tensor
        self._order = []          # LRU 顺序
        self.max_resident = 8     # 常驻张量上限
        self.bytes_resident = 0
        # 按层分组（model.layers.{i}. 前缀）
        self.layers = {}
        for e in self.header["tensors"]:
            name = e["name"]
            key = None
            if name.startswith("model.layers."):
                key = "model.layers." + name.split(".")[2]
            self.layers.setdefault(key if key else "__global__", []).append(e)

    # ------------------------------------------------------------------

    def _fh(self):
        if self._f is None:
            self._f = open(self.path, "rb")
        return self._f

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    # ------------------------------------------------------------------

    def _read_entry(self, e):
        """按 header 偏移读取单个张量（不物化整文件）。"""
        f = self._fh()
        f.seek(self.data_offset + e["offset"])
        data = f.read(e["data_nbytes"])
        scales = None
        if e.get("scales_nbytes"):
            scales = _fp32_from_bytes(f.read(e["scales_nbytes"]))
        if e["dtype"] in ("int4", "int3"):
            R, C = e["shape"]
            t = Int4Tensor(data, scales, R, C,
                           gatherable=e.get("gatherable", False),
                           bits=3 if e["dtype"] == "int3" else 4)
            return t
        if e["dtype"] == "int8":
            R, C = e["shape"]
            out = []
            for i in range(R):
                row = []
                for j in range(C):
                    row.append(float(int.from_bytes(data[i * C + j:i * C + j + 1],
                                                   "little", signed=True)) * scales[j])
                out.append(row)
            return out
        flat = _fp32_from_bytes(data)
        shp = e["shape"]
        if len(shp) == 2:
            r, c = shp
            return [flat[i * c:(i + 1) * c] for i in range(r)]
        return flat

    def _evict(self):
        while len(self._order) > self.max_resident:
            name = self._order.pop(0)
            t = self._cache.pop(name, None)
            if t is not None:
                self.bytes_resident -= _tensor_bytes(t)

    def get(self, name: str):
        """按名取张量（带 LRU 缓存）。"""
        if name in self._cache:
            self._order.remove(name)
            self._order.append(name)
            return self._cache[name]
        e = next((x for x in self.header["tensors"] if x["name"] == name), None)
        if e is None:
            raise KeyError(name)
        t = self._read_entry(e)
        self._cache[name] = t
        self._order.append(name)
        self.bytes_resident += _tensor_bytes(t)
        self._evict()
        return t

    def layer_names(self):
        return list(self.layers.keys())

    def get_layer(self, key: str) -> dict:
        """取一层的全部张量 -> {name: tensor}。"""
        return {e["name"]: self.get(e["name"]) for e in self.layers.get(key, [])}

    def release_layer(self, key: str):
        """释放一层的张量（层流式用）。"""
        for e in self.layers.get(key, []):
            t = self._cache.pop(e["name"], None)
            if t is not None:
                self.bytes_resident -= _tensor_bytes(t)
                if e["name"] in self._order:
                    self._order.remove(e["name"])

    def stats(self):
        return {
            "tensors": len(self.header["tensors"]),
            "resident": len(self._cache),
            "resident_bytes": self.bytes_resident,
            "max_resident": self.max_resident,
        }


def _tensor_bytes(t):
    if isinstance(t, Int4Tensor):
        return t.nbytes()
    if ops.HAS_NUMPY and isinstance(t, _np.ndarray):
        return int(t.nbytes)
    if t and isinstance(t[0], (list, tuple)):
        return sum(len(r) for r in t) * 4
    return len(t) * 4
