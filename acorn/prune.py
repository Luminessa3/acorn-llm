"""
acorn.prune — 结构化剪枝（FFN 神经元）+ 稀疏存储
===================================================
对象: Transformer 的 FFN 神经元（intermediate 通道 j）

  act[:, j] = silu(gate_out[:, j]) * up_out[:, j]   -> down_in[:, j]

剪枝通道 j（gate/up 的第 j 列 + down 的第 j 行一起置零）后:
  act[:, j] == 0 恒成立 -> down 第 j 行贡献恒为 0
  => 三个矩阵的该通道都可从存储与计算中剔除

评分: ||gate[:, j]|| + ||up[:, j]||（幅度法，无需校准数据）

存储: 每通道 1 bit 的存活位图 + 仅存活通道的紧凑 int4 数据
内核: 按位图跳过零通道（读更少的字节 = 更快的 decode）
"""
from __future__ import annotations

from . import _ops as ops

if ops.HAS_NUMPY:
    import numpy as _np


def score_ffn_neurons(gate_w, up_w):
    """每个 FFN 通道的重要性: ||gate[:,j]||_2 + ||up[:,j]||_2。

    gate_w/up_w: HF 布局 (out=FFN, in) —— 通道 j 即第 j 行。
    """
    g = _np.asarray(gate_w, dtype="float64")
    u = _np.asarray(up_w, dtype="float64")
    return _np.linalg.norm(g, axis=1) + _np.linalg.norm(u, axis=1)


def prune_ffn(model_params: dict, layers: list, ratio: float = 0.25,
              verbose: bool = True):
    """就地剪枝 FFN 神经元（置零），返回每层存活位图。

    model_params: {name: ndarray(HF (out,in) 布局)}
    layers: 层前缀列表，如 ["model.layers.0.", ...]
    ratio: 剪掉的比例（按幅度升序）
    """
    bitmaps = {}
    for pre in layers:
        gw = model_params.get(pre + "mlp.gate_proj.weight")
        uw = model_params.get(pre + "mlp.up_proj.weight")
        dw = model_params.get(pre + "mlp.down_proj.weight")
        if gw is None or uw is None or dw is None:
            continue
        score = score_ffn_neurons(gw, uw)
        n = len(score)
        k = max(1, int(n * (1.0 - ratio)))
        keep = _np.zeros(n, dtype=bool)
        keep[_np.argsort(score)[::-1][:k]] = True   # 幅度最大的 k 个存活
        # 置零: gate/up 的第 j 行（输出通道）, down 的第 j 列（输入通道）
        gw[~keep, :] = 0
        uw[~keep, :] = 0
        if isinstance(dw, _np.ndarray):
            dw[:, ~keep] = 0
        bitmaps[pre] = keep
    if verbose:
        total = sum(int(b.sum()) for b in bitmaps.values())
        cap = sum(len(b) for b in bitmaps.values())
        print(f"  [prune] FFN 神经元: 保留 {total}/{cap} "
              f"({total/max(cap,1):.1%}, 剪 {ratio:.0%})")
    return bitmaps


def bitmap_to_bytes(keep) -> bytes:
    """bool 数组 -> 紧凑位图（bit j = 通道 j 存活, MSB first per byte）。"""
    n = len(keep)
    buf = bytearray((n + 7) // 8)
    for i, v in enumerate(keep):
        if v:
            buf[i >> 3] |= 1 << (7 - (i & 7))
    return bytes(buf)


def bitmap_from_bytes(buf: bytes, n: int):
    """位图 -> bool 数组。"""
    keep = _np.zeros(n, dtype=bool)
    for i in range(n):
        keep[i] = bool(buf[i >> 3] >> (7 - (i & 7)) & 1)
    return keep


def compress_channels(packed_blocks: bytes, scales, keep):
    """从块布局数据中剔除零通道，返回 (compact_blocks, compact_scales)。

    块布局: 每通道 row_bytes = len(packed)//len(scales) 连续字节。
    """
    n = len(scales)
    rb = len(packed_blocks) // n
    keep_idx = [i for i in range(n) if keep[i]]
    out = bytearray(rb * len(keep_idx))
    pos = 0
    for i in keep_idx:
        out[pos:pos + rb] = packed_blocks[i * rb:(i + 1) * rb]
        pos += rb
    return bytes(out), [scales[i] for i in keep_idx]
