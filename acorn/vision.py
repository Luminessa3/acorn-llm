"""
acorn.vision — 多模态支持（视觉塔 + 投影器 + 图像解码）
=========================================================
零依赖实现, 覆盖 LLaVA / Gemma 3 一类 "视觉塔 + projector" 架构:

    图像 -> 预处理(解码/缩放/归一化) -> 视觉塔(ViT/SigLIP 风格)
         -> 选 token -> projector(线性/MLP) -> 注入 LLM 的 embedding 序列

组成:
  - decode_png(bytes)      : 零依赖 PNG 解码 (zlib + 反滤波, 8bit, 非隔行)
  - preprocess_image(...)   : 解码 -> 缩放(双线性) -> 归一化 -> (3, S, S) float32
  - VisionTower             : patch embed + N 个 pre-LN transformer 块 + 末端 LN
  - Projector               : linear / mlp(2 层, GELU), int4 权重直接可用
  - MultimodalModel         : 视觉塔 + projector + LLM, 负责把图像 embedding 注入 LLM

设计取舍(诚实说明):
  - 只实现 PNG(零依赖)。JPEG 需 Pillow(可选依赖) —— 见 decode_image。
  - 视觉塔按 "ViT/SigLIP 通用形态" 实现: patch_embed + pre-LN + MHA + GELU MLP。
    具体 checkpoint 的张量命名/结构需在转换时映射(见 multimodal.convert_vision)。
  - 图像 token 选择: "all"(全部 patch) 或 "uniform"(均匀抽样 N 个)。
"""
from __future__ import annotations

import math
import os
import struct
import zlib

from . import _ops as ops

if ops.HAS_NUMPY:
    import numpy as _np

__all__ = [
    "decode_png", "decode_image", "preprocess_image", "VisionTower",
    "Projector", "MultimodalModel", "build_mm_config", "load_mm_sidecar",
    "save_mm_sidecar",
]


# ==========================================================================
# PNG 解码（零依赖）
# ==========================================================================

def decode_png(data: bytes):
    """解码 PNG -> (H, W, 3) uint8。

    支持: 8bit, 灰度/RGB/调色板/灰度+A/RGBA, 非隔行。
    不支持: 16bit、隔行(Adam7) —— 报错而非静默出错。
    """
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("不是 PNG 文件")
    pos = 8
    width = height = bitdepth = colortype = interlace = None
    idat = bytearray()
    palette = None
    trns = None
    while pos < len(data):
        if pos + 8 > len(data):
            break
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            (width, height, bitdepth, colortype, comp, filt,
             interlace) = struct.unpack(">IIBBBBB", body)
        elif typ == b"PLTE":
            palette = body
        elif typ == b"tRNS":
            trns = body
        elif typ == b"IDAT":
            idat += body
        elif typ == b"IEND":
            break
    if width is None:
        raise ValueError("PNG 缺少 IHDR")
    if bitdepth != 8:
        raise ValueError(f"暂只支持 8bit PNG(实际 {bitdepth})")
    if interlace:
        raise ValueError("暂不支持隔行(Adam7) PNG")
    if comp != 0 or filt != 0:
        raise ValueError("不支持的 PNG 压缩/过滤方式")

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(colortype)
    if channels is None:
        raise ValueError(f"不支持的 PNG 颜色类型 {colortype}")
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = bytearray(height * stride)
    prev = bytearray(stride)
    p = 0
    for y in range(height):
        ft = raw[p]
        p += 1
        line = bytearray(raw[p:p + stride])
        p += stride
        if ft == 1:                       # Sub
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif ft == 2:                     # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ft == 3:                     # Average
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:                     # Paeth
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                pp = a + b - c
                pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 0xFF
        elif ft != 0:
            raise ValueError(f"未知的 PNG 行过滤器 {ft}")
        out[y * stride:(y + 1) * stride] = line
        prev = line

    if not ops.HAS_NUMPY:
        raise RuntimeError("PNG 解码需要 NumPy")
    arr = _np.frombuffer(bytes(out), dtype=_np.uint8).reshape(height, width, channels)
    if colortype == 0:                   # 灰度
        rgb = _np.repeat(arr[:, :, :1], 3, axis=2)
    elif colortype == 2:                 # RGB
        rgb = arr
    elif colortype == 3:                 # 调色板
        if palette is None:
            raise ValueError("调色板 PNG 缺少 PLTE")
        pal = _np.frombuffer(palette, dtype=_np.uint8).reshape(-1, 3)
        idx = arr[:, :, 0].astype(_np.int32)
        rgb = pal[idx]
    elif colortype == 4:                 # 灰度 + alpha
        g = arr[:, :, 0]
        rgb = _np.repeat(g[:, :, None], 3, axis=2)
    else:                                # RGBA
        rgb = arr[:, :, :3]
    return _np.ascontiguousarray(rgb)


def decode_image(path_or_bytes):
    """按扩展名/魔数解码图像 -> (H, W, 3) uint8。

    PNG 零依赖支持; JPEG 需 Pillow(可选), 否则报错(不静默降级)。
    """
    if isinstance(path_or_bytes, (bytes, bytearray)):
        data = bytes(path_or_bytes)
        name = ""
    else:
        with open(path_or_bytes, "rb") as f:
            data = f.read()
        name = str(path_or_bytes).lower()
    if data[:8] == b"\x89PNG\r\n\x1a\n" or name.endswith(".png"):
        return decode_png(data)
    if data[:2] == b"\xff\xd8" or name.endswith((".jpg", ".jpeg")):
        try:
            from PIL import Image  # 可选依赖
        except Exception:
            raise RuntimeError(
                "JPEG 需要 Pillow: pip install pillow（PNG 无需任何依赖）")
        import io
        return _np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    raise ValueError("只支持 PNG（零依赖）与 JPEG（需 Pillow）")


def preprocess_image(path_or_bytes, image_size: int, mean=None, std=None):
    """图像 -> (3, S, S) float32, 已归一化。

    mean/std: 长度 3 的序列(缺省用 CLIP/SigLIP 常用的 0.5/0.5)。
    """
    rgb = decode_image(path_or_bytes)            # (H, W, 3) uint8
    x = rgb.astype(_np.float32) / 255.0
    # 双线性缩放到 (S, S)
    S = int(image_size)
    H, W = x.shape[:2]
    if (H, W) != (S, S):
        yi = (_np.arange(S) + 0.5) * (H / S) - 0.5
        xi = (_np.arange(S) + 0.5) * (W / S) - 0.5
        y0 = _np.floor(yi).astype(_np.int64)
        x0 = _np.floor(xi).astype(_np.int64)
        y1 = _np.clip(y0 + 1, 0, H - 1)
        x1 = _np.clip(x0 + 1, 0, W - 1)
        y0c = _np.clip(y0, 0, H - 1)
        x0c = _np.clip(x0, 0, W - 1)
        wy = (yi - y0)[:, None, None]      # (S,1,1) —— 需匹配 (S,W,3)
        wx = (xi - x0)[None, :, None]      # (1,S,1)
        x = (x[y0c][:, x0c] * (1 - wy) * (1 - wx) +
             x[y1][:, x0c] * wy * (1 - wx) +
             x[y0c][:, x1] * (1 - wy) * wx +
             x[y1][:, x1] * wy * wx)
    x = x.transpose(2, 0, 1).astype(_np.float32)      # (3, S, S)
    if mean is not None and std is not None:
        m = _np.asarray(mean, dtype=_np.float32)[:, None, None]
        s = _np.asarray(std, dtype=_np.float32)[:, None, None]
        x = (x - m) / s
    return _np.ascontiguousarray(x)


# ==========================================================================
# 视觉塔
# ==========================================================================

def _ln(x, w, b, eps=1e-6):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / _np.sqrt(var + eps) * w + b


def _gelu(x):
    # tanh 近似(与多数 ViT 一致)
    return 0.5 * x * (1.0 + _np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def _softmax(x, axis=-1):
    mx = x.max(axis=axis, keepdims=True)
    e = _np.exp(x - mx)
    return e / e.sum(axis=axis, keepdims=True)


def _linear(x, w, b=None):
    """方向自适应的线性层。

    - Int4Tensor: 恒为 acorn 块布局 (in_dim, out_dim) -> 直接 matmul
    - numpy: 兼容 HF 的 (out, in) 与 acorn 的 (in, out) 两种摆放
    """
    import numpy as _np
    if hasattr(w, "in_dim"):          # Int4Tensor
        y = ops.matmul(x, w)
    else:
        arr = w if isinstance(w, _np.ndarray) else _np.asarray(w)
        if arr.ndim != 2:
            raise ValueError(f"权重应为 2D, 实际 {arr.shape}")
        if arr.shape[1] == x.shape[-1] and arr.shape[0] != x.shape[-1]:
            y = ops.matmul(x, arr.T)          # (out, in) -> 转置
        else:
            y = ops.matmul(x, arr)             # (in, out)
    if b is not None:
        y = y + b[None, :]
    return y


class VisionTower:
    """ViT/SigLIP 风格的视觉塔(patch embed + pre-LN transformer 块)。

    params 命名约定(转换时映射到 checkpoint):
      patch_embed.weight / patch_embed.bias
      pos_embed                       (可选)
      blocks.{i}.ln1.weight / .bias, attn.qkv.weight / .bias,
                 attn.proj.weight / .bias, ln2.weight / .bias,
                 mlp.fc1.weight / .bias, mlp.fc2.weight / .bias
      norm.weight / norm.bias         (末端归一化, 可选)
    """

    def __init__(self, cfg: dict, params: dict):
        self.cfg = cfg
        self.params = params
        self.patch_size = int(cfg.get("patch_size", 14))
        self.image_size = int(cfg.get("image_size", 224))
        self.hidden = int(cfg.get("hidden_size", cfg.get("vision_hidden", 768)))
        self.n_heads = int(cfg.get("num_heads", cfg.get("vision_heads", 12)))
        self.n_layers = int(cfg.get("num_layers", cfg.get("vision_layers", 12)))
        self.mlp_ratio = float(cfg.get("mlp_ratio", 4.0))

    def _p(self, name):
        if name not in self.params:
            raise KeyError(f"视觉塔缺少张量 {name}")
        return self.params[name]

    def _mat(self, x, w, b=None):
        return _linear(x, w, b)

    def forward(self, pixel_values):
        """pixel_values: (3, S, S) float32 -> (n_patches, hidden) float32"""
        cfg = self.cfg
        p = self.patch_size
        S = self.image_size
        C = pixel_values.shape[0]
        if pixel_values.shape[1] != S or pixel_values.shape[2] != S:
            raise ValueError(f"图像尺寸应为 {S}x{S}, 实际 "
                             f"{pixel_values.shape[1]}x{pixel_values.shape[2]}")
        n = S // p
        # patch 化: (3,S,S) -> (n*n, 3*p*p)
        patches = pixel_values.reshape(C, n, p, n, p).transpose(1, 3, 0, 2, 4)
        patches = patches.reshape(n * n, C * p * p)
        w = self._p("patch_embed.weight")
        b = self._p("patch_embed.bias") if "patch_embed.bias" in self.params else None
        x = _linear(patches, w, b)
        if "pos_embed" in self.params:
            x = x + self._p("pos_embed")
        for i in range(self.n_layers):
            pre = f"blocks.{i}."
            h = _ln(x, self._p(pre + "ln1.weight"), self._p(pre + "ln1.bias"))
            qkv = _linear(h, self._p(pre + "attn.qkv.weight"),
                          self._p(pre + "attn.qkv.bias")
                          if pre + "attn.qkv.bias" in self.params else None)
            nh = self.n_heads
            hd = self.hidden // nh
            t = x.shape[0]
            qkv = qkv.reshape(t, 3, nh, hd).transpose(1, 0, 2, 3)   # (3,t,nh,hd)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = _np.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
            att = _softmax(att, axis=-1)
            o = _np.einsum("hts,shd->thd", att, v).reshape(t, self.hidden)
            o = _linear(o, self._p(pre + "attn.proj.weight"),
                        self._p(pre + "attn.proj.bias")
                        if pre + "attn.proj.bias" in self.params else None)
            x = x + o
            h = _ln(x, self._p(pre + "ln2.weight"), self._p(pre + "ln2.bias"))
            h = _gelu(_linear(h, self._p(pre + "mlp.fc1.weight"),
                              self._p(pre + "mlp.fc1.bias")
                              if pre + "mlp.fc1.bias" in self.params else None))
            h = _linear(h, self._p(pre + "mlp.fc2.weight"),
                        self._p(pre + "mlp.fc2.bias")
                        if pre + "mlp.fc2.bias" in self.params else None)
            x = x + h
        if "norm.weight" in self.params:
            x = _ln(x, self._p("norm.weight"), self._p("norm.bias"))
        return _np.ascontiguousarray(x.astype("float32"))


class Projector:
    """视觉 hidden -> LLM dim 的投影器(linear 或 2 层 MLP)。"""

    def __init__(self, cfg: dict, params: dict):
        self.cfg = cfg
        self.params = params
        self.kind = cfg.get("kind", cfg.get("projector", "linear"))

    def _p(self, name):
        if name not in self.params:
            raise KeyError(f"projector 缺少张量 {name}")
        return self.params[name]

    def forward(self, feats):
        if self.kind in ("linear", "mlp1", "none"):
            return _linear(feats, self._p("weight"),
                           self._p("bias") if "bias" in self.params else None)
        # mlp: fc1 -> GELU -> fc2
        h = _gelu(_linear(feats, self._p("fc1.weight"),
                          self._p("fc1.bias")
                          if "fc1.bias" in self.params else None))
        return _linear(h, self._p("fc2.weight"),
                        self._p("fc2.bias") if "fc2.bias" in self.params else None)


def select_tokens(feats, select):
    """选取视觉 token: "all" 全留; 整数 = 均匀空间抽样(保留行优先顺序)。"""
    if select in (None, "all", 0):
        return feats
    n = feats.shape[0]
    k = int(select)
    if k >= n:
        return feats
    idx = _np.linspace(0, n - 1, k).round().astype(_np.int64)
    return _np.ascontiguousarray(feats[idx])


class MultimodalModel:
    """视觉塔 + projector + LLM: 把图像 embedding 注入 LLM 的输入序列。

    用法:
        mm = MultimodalModel.from_sidecar(llm_model, "model.mm")
        mm.set_image("cat.png")            # 设定待注入的图像
        logits, cache = mm.forward(ids)    # ids 内含 image_token_id 个占位
    """

    def __init__(self, llm, vision: VisionTower, projector: Projector,
                 image_token_id: int, select="all", mean=None, std=None,
                 image_token_text="<image>"):
        self.llm = llm
        self.vision = vision
        self.projector = projector
        self.image_token_id = int(image_token_id)
        self.image_token_text = image_token_text
        self.select = select
        self.mean = mean
        self.std = std
        self._pending = None      # [(n_tok, d)] 待注入的图像 embedding

    # ---- 图像 ----

    def encode_image(self, path_or_bytes):
        """图像 -> (n_tokens, llm_dim) float32"""
        pix = preprocess_image(path_or_bytes, self.vision.image_size,
                               self.mean, self.std)
        feats = self.vision.forward(pix)
        feats = select_tokens(feats, self.select)
        return _np.ascontiguousarray(self.projector.forward(feats).astype("float32"))

    def set_image(self, path_or_bytes):
        """设定下一轮要注入的图像(可多次调用 -> 多图)。"""
        emb = self.encode_image(path_or_bytes)
        if self._pending is None:
            self._pending = [emb]
        else:
            self._pending.append(emb)
        return emb.shape[0]

    def clear_images(self):
        self._pending = None

    @property
    def n_image_tokens(self):
        if not self._pending:
            return 0
        return sum(e.shape[0] for e in self._pending)

    # ---- LLM 侧 ----

    def forward(self, ids, cache=None):
        """ids 内每个 image_token_id 占位会被对应的图像 embedding 替换。

        一张图占 N 个连续位置(与 expand_placeholders 的展开一致)。
        """
        if not self._pending:
            return self.llm.forward(ids, cache=cache)
        counts = [e.shape[0] for e in self._pending]
        ids = list(ids)
        extra = []
        i, k = 0, 0
        while i < len(ids):
            if ids[i] == self.image_token_id and k < len(counts):
                n = counts[k]
                emb = self._pending[k]
                for j in range(min(n, emb.shape[0])):
                    extra.append((i + j, emb[j]))
                i += n
                k += 1
            else:
                i += 1
        out = self.llm.forward(ids, cache=cache,
                               extra_embeds=extra if extra else None)
        self._pending = None
        return out

    @staticmethod
    def expand_placeholders(ids, image_token_id, counts):
        """把每个图像占位 token 展开成 counts[i] 个连续占位 id。

        (LLM 的序列里图像占 N 个位置, 注意力才能对上)
        """
        out = []
        k = 0
        for t in ids:
            if t == image_token_id and k < len(counts):
                out.extend([t] * int(counts[k]))
                k += 1
            else:
                out.append(t)
        return out


# ==========================================================================
# 旁挂文件(<model>.mm): 视觉塔 + projector + 配置
# ==========================================================================

def build_mm_config(vision_cfg: dict, projector_cfg: dict,
                    image_token: str = "<image>") -> dict:
    return {"format": "acorn-mm", "version": 1,
            "vision": dict(vision_cfg), "projector": dict(projector_cfg),
            "image_token": image_token}


def save_mm_sidecar(path: str, mm_cfg: dict, tensor_specs: list) -> str:
    from .pack import save_acorn
    return save_acorn(path, mm_cfg, tensor_specs, vocab=[])


def load_mm_sidecar(path: str):
    """读 .mm 旁挂 -> (mm_cfg, params)。"""
    from .pack import load_acorn
    cfg, params, _ = load_acorn(path, lazy_int4=False)
    return cfg, params
