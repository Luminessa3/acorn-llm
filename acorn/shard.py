"""
acorn.shard — 多分片 safetensors 流式转换（大模型专用）
========================================================
问题: 8B 模型 bf16 分 5 片共 16.4GB, 而机器只有 16.5GB RAM
     —— 任何"全量读入"的转换都会 OOM。

方案: 按 index.json 的 张量→分片 映射, 逐张量:
        seek 定位 -> 读单张量(~200MB 峰值) -> 转置量化 -> 流式写出
     RAM 峰值 = 单张量 fp32 + 量化缓冲 ≈ 500MB, 与模型总大小无关。

这是"70B 在 16GB 内存笔记本上转换"的同一条路径。
"""
from __future__ import annotations

import json
import os

from . import _ops as ops
from .llama import INT4_GROUP, _eff_group, _group_for
from .pack import save_acorn_stream, quantize_int4_blocks

if ops.HAS_NUMPY:
    import numpy as _np

from .safetensors import read_header, read_tensor


class ShardReader:
    """按 index.json 在多个 safetensors 分片间定位并读取张量。"""

    def __init__(self, model_dir: str):
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(idx_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        self.mapping = index["weight_map"]          # name -> filename
        self.dir = model_dir
        self._headers = {}                          # file -> (header, data_off)

    def _hdr(self, fname):
        if fname not in self._headers:
            self._headers[fname] = read_header(
                os.path.join(self.dir, fname))
        return self._headers[fname]

    def names(self):
        return list(self.mapping.keys())

    def shape(self, name):
        h, _ = self._hdr(self.mapping[name])
        return tuple(h[name]["shape"])

    def read(self, name):
        """读取单个张量 -> ndarray（fp32）。"""
        f = self.mapping[name]
        header, data_off = self._hdr(f)
        return read_tensor(os.path.join(self.dir, f), name, header, data_off)


def convert_sharded(model_dir: str, out_path, config, verbose=True,
                    group=None,
                    fuse=True, quantize=True):
    """分片 safetensors -> .acorn（全流式, RAM 峰值 ≈ 单张量）。

    config: LlamaConfig（qk_norm 等按目标模型填）
    """
    grp = _group_for(getattr(config, "hidden_size", 0)) if group is None else int(group)
    rd = ShardReader(model_dir)
    names = rd.names()
    n_layers = config.num_hidden_layers
    pre_l = lambda li: f"model.layers.{li}."

    # ---- 组装输出张量清单（含融合） ----
    plan = []           # (out_name, [src_names], out_shape_after_transpose, kind)
    skip = set()
    for li in range(n_layers):
        pre = pre_l(li)
        if fuse:
            qkvn = [pre + f"self_attn.{n}_proj.weight" for n in ("q", "k", "v")]
            if all(n in rd.mapping for n in qkvn):
                plan.append((pre + "self_attn.qkv_proj.weight", qkvn, "mat", True))
                skip.update(qkvn)
                bqkvn = [pre + f"self_attn.{n}_proj.bias" for n in ("q", "k", "v")]
                if all(n in rd.mapping for n in bqkvn):
                    plan.append((pre + "self_attn.qkv_proj.bias", bqkvn, "bias_fused", False))
                    skip.update(bqkvn)
            gun = [pre + f"mlp.{n}_proj.weight" for n in ("gate", "up")]
            if all(n in rd.mapping for n in gun):
                plan.append((pre + "mlp.gate_up_proj.weight", gun, "mat", True))
                skip.update(gun)
    for n in names:
        if n in skip:
            continue
        plan.append((n, [n], "mat" if len(rd.shape(n)) == 2 else "vec", False))

    # ---- header specs（先算字节数, 供 save_acorn_stream 写头） ----
    header_specs = []
    read_order = []          # 与 data_iter 产出对齐
    for out_name, srcs, kind, _ in plan:
        if kind == "bias_fused":
            total = sum(rd.shape(s)[0] for s in srcs)
            header_specs.append({"name": out_name, "dtype": "fp32",
                                 "shape": [total], "scales": None})
            read_order.append((out_name, srcs, kind))
        elif kind == "mat":
            rows = sum(rd.shape(s)[0] for s in srcs)   # (out..) 融合相加
            cols = rd.shape(srcs[0])[1]
            is_embed = out_name.endswith("embed_tokens.weight")
            if is_embed and getattr(config, "embed_fp16", False):
                header_specs.append({"name": out_name, "dtype": "fp16",
                                     "shape": [cols, rows], "scales": None,
                                     "layout": None, "gatherable": True})
            else:
                header_specs.append({"name": out_name, "dtype": "int4",
                                     "shape": [cols, rows],
                                     "scales": [0.0] * rows *
                                     ((cols + grp - 1) // grp if grp else 1),
                                     "layout": "blocks",
                                     "group": grp,
                                     "gatherable": is_embed})
            read_order.append((out_name, srcs, kind))
        else:
            header_specs.append({"name": out_name, "dtype": "fp32",
                                 "shape": list(rd.shape(out_name)), "scales": None})
            read_order.append((out_name, srcs, kind))

    # ---- 流式产出 ----
    def data_iter():
        import struct
        for out_name, srcs, kind in read_order:
            if kind == "bias_fused":
                arrs = [rd.read(s).astype("float32") for s in srcs]
                cat = _np.concatenate(arrs, axis=0)
                yield cat.astype("float32").tobytes(), None
                del arrs, cat
                continue
            if kind == "mat":
                arrs = [rd.read(s).astype("float32") for s in srcs]
                cat = arrs[0] if len(arrs) == 1 else _np.concatenate(arrs, axis=0)
                if out_name.endswith("embed_tokens.weight"):
                    if getattr(config, "embed_fp16", False):
                        # 存 acorn 约定布局 (d, V): 转置一次
                        yield cat.T.astype("float16").tobytes(), None
                    else:
                        from .pack import quantize_int4_rowblocks
                        packed, scales = quantize_int4_rowblocks(
                            cat, group=grp)
                        yield packed, scales
                    del arrs, cat
                    continue
                at = cat.T                                     # (out,in)->(in,out)
                if quantize:
                    packed, scales = quantize_int4_blocks(at, group=grp)
                    yield packed, scales
                else:
                    yield at.astype("float32").tobytes(), None
                del arrs, cat, at
                continue
            # vec（norm 增益 / 偏置 / 其他 1D）
            a = rd.read(out_name)
            flat = a.reshape(-1).astype("float32") if ops.HAS_NUMPY else a
            yield flat.tobytes(), None

    save_acorn_stream(out_path, config.to_dict(), header_specs, [], data_iter())
    if verbose:
        import os as _os
        sz = _os.path.getsize(out_path)
        print(f"  [shard] 转换完成: {out_path} ({sz/1e9:.2f} GB, "
              f"{len(header_specs)} 张量)")
    return out_path
