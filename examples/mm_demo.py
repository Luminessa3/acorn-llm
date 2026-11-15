"""
examples/mm_demo.py — 多模态端到端演示（图像输入 + 图像输出）
==============================================================
用法:
    python examples/mm_demo.py <图像.png> [--out 输出.png]

流程:
  输入图像(PNG) -> 预处理 -> 视觉塔(合成权重) -> projector -> 小 LLM
  输出:
    1) 终端: 每个 patch 的注意力热力图文本预览 + LLM 生成的(无意义)文本
    2) 文件: 注意力热力图 PNG（视觉模型"看了哪里"—— 真实的模型产物）
    3) 文件: 输入的缩略重建图

诚实说明: 权重是随机初始化的合成权重 —— 本演示验证的是【完整管线】
（解码/预处理/视觉塔/投影/注入/生成/热力图导出）, 不是模型智能。
"""
import argparse
import os
import struct
import sys
import zlib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import acorn
from acorn.llama import LlamaConfig, LlamaModel
from acorn.vision import (VisionTower, Projector, MultimodalModel,
                          preprocess_image, decode_image)

# ---------------- PNG 写出（零依赖） ----------------

def write_png(path, rgb):
    """(H, W, 3) uint8 -> PNG（无过滤, zlib 压缩）。"""
    H, W, _ = rgb.shape
    raw = bytearray()
    for y in range(H):
        raw.append(0)
        raw += bytes(rgb[y].reshape(-1))
    comp = zlib.compress(bytes(raw), 9)

    def chunk(t, d):
        c = t + d
        return struct.pack(">I", len(d)) + c + struct.pack(">I", zlib.crc32(c))
    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", comp))
        f.write(chunk(b"IEND", b""))


def heatmap_png(path, attn, n_side):
    """注意力权重 -> 热力图 PNG（蓝->红）。"""
    a = np.asarray(attn, dtype=np.float32)
    a = (a - a.min()) / (a.max() - a.min() + 1e-9)
    grid = a.reshape(n_side, n_side)
    # 放大 24x 更醒目
    S = n_side * 24
    big = np.kron(grid, np.ones((24, 24)))
    # 蓝(冷) -> 红(热)
    r = (big * 255).astype(np.uint8)
    b = ((1 - big) * 255).astype(np.uint8)
    g = (np.abs(big - 0.5) * 2 * 160).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    write_png(path, rgb)


# ---------------- 构建合成多模态模型 ----------------

def build_tiny_mm(seed=0):
    rng = np.random.default_rng(seed)
    # --- 小 LLM (2 层, d=64) ---
    V, d, L = 256, 64, 2
    cfg = LlamaConfig(vocab_size=V, hidden_size=d, num_hidden_layers=L,
                      num_attention_heads=4, num_key_value_heads=2,
                      intermediate_size=128, max_position_embeddings=512,
                      tie_word_embeddings=True)
    params = {"model.embed_tokens.weight":
              (rng.standard_normal((V, d)).astype("float32") * 0.1),
              "model.norm.weight": np.ones(d, dtype="float32")}
    dq = cfg.num_attention_heads * cfg.head_dim
    dk = cfg.num_key_value_heads * cfg.head_dim
    for i in range(L):
        pre = f"model.layers.{i}."
        params[pre + "input_layernorm.weight"] = np.ones(d, dtype="float32")
        params[pre + "post_attention_layernorm.weight"] = np.ones(d, dtype="float32")
        params[pre + "self_attn.qkv_proj.weight"] = (
            rng.standard_normal((dq + 2 * dk, d)).astype("float32") * 0.1)
        params[pre + "self_attn.o_proj.weight"] = (
            rng.standard_normal((d, d)).astype("float32") * 0.1)
        params[pre + "mlp.gate_up_proj.weight"] = (
            rng.standard_normal((2 * 128, d)).astype("float32") * 0.1)
        params[pre + "mlp.down_proj.weight"] = (
            rng.standard_normal((d, 128)).astype("float32") * 0.1)
    llm = LlamaModel(cfg, params, layout="hf")

    # --- 视觉塔 (patch=8, 图 64x64 -> 8x8=64 patches, hidden=32) ---
    S, P, HV, NV = 64, 8, 32, 2
    vcfg = {"patch_size": P, "image_size": S, "hidden_size": HV,
            "num_heads": 4, "num_layers": 2, "mlp_ratio": 2.0}
    vp = {
        "patch_embed.weight": (rng.standard_normal((HV, 3 * P * P))
                               .astype("float32") * 0.08),
        "patch_embed.bias": np.zeros(HV, dtype="float32"),
        "pos_embed": (rng.standard_normal(((S // P) ** 2, HV))
                      .astype("float32") * 0.02),
        "norm.weight": np.ones(HV, dtype="float32"),
        "norm.bias": np.zeros(HV, dtype="float32"),
    }
    for i in range(NV):
        pre = f"blocks.{i}."
        for nm in ("ln1", "ln2"):
            vp[pre + nm + ".weight"] = np.ones(HV, dtype="float32")
            vp[pre + nm + ".bias"] = np.zeros(HV, dtype="float32")
        vp[pre + "attn.qkv.weight"] = (rng.standard_normal((3 * HV, HV))
                                       .astype("float32") * 0.08)
        vp[pre + "attn.qkv.bias"] = np.zeros(3 * HV, dtype="float32")
        vp[pre + "attn.proj.weight"] = (rng.standard_normal((HV, HV))
                                        .astype("float32") * 0.08)
        vp[pre + "attn.proj.bias"] = np.zeros(HV, dtype="float32")
        vp[pre + "mlp.fc1.weight"] = (rng.standard_normal((2 * HV, HV))
                                      .astype("float32") * 0.08)
        vp[pre + "mlp.fc1.bias"] = np.zeros(2 * HV, dtype="float32")
        vp[pre + "mlp.fc2.weight"] = (rng.standard_normal((HV, 2 * HV))
                                      .astype("float32") * 0.08)
        vp[pre + "mlp.fc2.bias"] = np.zeros(HV, dtype="float32")
    vt = VisionTower(vcfg, vp)
    proj = Projector({"kind": "mlp"}, {
        "fc1.weight": (rng.standard_normal((HV, HV)).astype("float32") * 0.1),
        "fc1.bias": np.zeros(HV, dtype="float32"),
        "fc2.weight": (rng.standard_normal((d, HV)).astype("float32") * 0.1),
        "fc2.bias": np.zeros(d, dtype="float32")})
    mm = MultimodalModel(llm, vt, proj, image_token_id=250,
                         select="all", image_token_text="<image>")
    return mm, cfg, vcfg, vt


def vision_attention(vt, pix):
    """取视觉塔最后一层对 [CLS=patch0] 的注意力（"看了哪里"）。"""
    import math
    from acorn.vision import _linear
    p = vt.patch_size
    S = vt.image_size
    C = pix.shape[0]
    n = S // p
    patches = pix.reshape(C, n, p, n, p).transpose(1, 3, 0, 2, 4)
    patches = patches.reshape(n * n, C * p * p)
    x = _linear(patches, vt._p("patch_embed.weight"),
                vt._p("patch_embed.bias") if "patch_embed.bias" in vt.params else None)
    if "pos_embed" in vt.params:
        x = x + vt._p("pos_embed")
    pre = f"blocks.{vt.n_layers - 1}."
    h = ((x - x.mean(-1, keepdims=True))
         / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
         * vt._p(pre + "ln1.weight") + vt._p(pre + "ln1.bias"))
    qkv = _linear(h, vt._p(pre + "attn.qkv.weight"),
                  vt._p(pre + "attn.qkv.bias"))
    nh, hd = vt.n_heads, vt.hidden // vt.n_heads
    t = x.shape[0]
    qkv = qkv.reshape(t, 3, nh, hd).transpose(1, 0, 2, 3)
    q, k, v = qkv[0], qkv[1], qkv[2]
    att = np.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
    att = att - att.max(-1, keepdims=True)
    att = np.exp(att)
    att /= att.sum(-1, keepdims=True)
    return att[0].mean(0)          # 平均所有头 -> 每个 patch 的注意力


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="输入图像(PNG; 零依赖)")
    ap.add_argument("--out", default=None, help="热力图输出路径")
    args = ap.parse_args()

    print("构建合成多模态模型(视觉塔 2 层 + projector MLP + LLM 2 层)...")
    mm, cfg, vcfg, vt = build_tiny_mm()
    n_side = vcfg["image_size"] // vcfg["patch_size"]

    # 1) 图像输入
    print(f"\n[1] 输入图像: {args.image}")
    rgb = decode_image(args.image)
    print(f"    原始 {rgb.shape[1]}x{rgb.shape[0]} -> "
          f"预处理 {vcfg['image_size']}x{vcfg['image_size']}")
    pix = preprocess_image(args.image, vcfg["image_size"],
                           mean=[0.5] * 3, std=[0.5] * 3)

    # 2) 注意力热力图（图像输出）
    attn = vision_attention(vt, pix)
    out_png = args.out or (os.path.splitext(args.image)[0] + ".attn.png")
    heatmap_png(out_png, attn, n_side)
    top = np.argsort(attn)[::-1][:5]
    print(f"\n[2] 视觉塔注意力(最关注的 5 个 patch): {list(map(int, top))}")
    print(f"    -> 热力图已写出: {out_png}")

    # 3) 图像 -> embedding -> 注入 LLM 生成
    n_tok = mm.set_image(args.image)
    print(f"\n[3] 图像 -> {n_tok} 个视觉 token(注入 LLM)")
    ids = [1, mm.image_token_id, 2]
    ids = mm.expand_placeholders(ids, mm.image_token_id, [n_tok])
    lg, cache = mm.forward(ids)
    gen = []
    for _ in range(12):
        nid = int(np.asarray(lg).argmax())
        gen.append(nid)
        lg, cache = mm.forward([nid], cache=cache)
    print(f"    LLM 生成 token: {gen}")
    print("    (合成权重 -> 文本无语义, 本演示验证的是管线)")

    print("\n完成: 输入图像 -> 视觉塔 -> 注意力热力图(图像输出) -> "
          "embedding 注入 -> LLM 生成")


if __name__ == "__main__":
    main()
