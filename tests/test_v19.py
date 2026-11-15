"""
test_v19.py — 多模态管线（视觉塔 + projector + 图像注入）
================================================================
覆盖:
  1. 零依赖 PNG 解码（自己造 PNG: zlib 压缩 + 滤波器 0）
  2. 图像预处理（缩放 + 归一化）
  3. 视觉塔前向（合成 ViT 权重）-> (n_patches, hidden)
  4. Projector（linear / mlp）
  5. 端到端: 合成 .mm 旁挂 + 合成 LLM -> 图像 embedding 注入 LLM 输入序列
  6. 占位展开: 一个图像占位 -> N 个位置
  7. ChatSession: add_image + 文本+图像同轮
"""
import os
import struct
import sys
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def make_png(w, h, pixels):
    """造一张 PNG（8bit RGB, 过滤器 0）。pixels: (h,w,3) uint8-like 列表。"""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            r, g, b = pixels[y][x]
            raw += bytes((r, g, b))
    comp = zlib.compress(bytes(raw), 9)

    def chunk(typ, data):
        c = typ + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I",
                                                               zlib.crc32(c))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", comp) + chunk(b"IEND", b""))


def test_png_decode():
    from acorn.vision import decode_png
    import numpy as np
    W, H = 5, 3
    px = [[(x * 40 % 256, y * 80 % 256, 7) for x in range(W)] for y in range(H)]
    png = make_png(W, H, px)
    img = decode_png(png)
    assert img.shape == (H, W, 3), img.shape
    assert img.dtype.name == "uint8", img.dtype
    for y in range(H):
        for x in range(W):
            assert tuple(int(v) for v in img[y, x]) == px[y][x], (x, y)
    ok("零依赖 PNG 解码", True, f"({W}x{H})")


def test_preprocess():
    from acorn.vision import preprocess_image
    import numpy as np
    W, H = 8, 6
    px = [[(200, 100, 50) for _ in range(W)] for _ in range(H)]
    pix = preprocess_image(make_png(W, H, px), image_size=4,
                           mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    assert pix.shape == (3, 4, 4), pix.shape
    assert abs(float(pix[0].mean()) - (200 / 255 - 0.5) / 0.5) < 1e-5
    ok("预处理(缩放+归一化)", True, f"(-> {pix.shape})")


def _tiny_vision_cfg(patch=2, size=4, hidden=8, heads=2, layers=1):
    return {"patch_size": patch, "image_size": size, "hidden_size": hidden,
            "num_heads": heads, "num_layers": layers, "mlp_ratio": 2.0}


def test_vision_tower():
    from acorn.vision import VisionTower
    import numpy as np
    cfg = _tiny_vision_cfg()
    h = cfg["hidden_size"]
    p = cfg["patch_size"]
    S = cfg["image_size"]
    n_p = (S // p) ** 2
    rng = np.random.default_rng(0)
    params = {
        "patch_embed.weight": rng.standard_normal((h, 3 * p * p)).astype("float32") * 0.1,
        "patch_embed.bias": np.zeros(h, dtype="float32"),
        "pos_embed": rng.standard_normal((n_p, h)).astype("float32") * 0.1,
        "norm.weight": np.ones(h, dtype="float32"),
        "norm.bias": np.zeros(h, dtype="float32"),
    }
    for i in range(cfg["num_layers"]):
        pre = f"blocks.{i}."
        params[pre + "ln1.weight"] = np.ones(h, dtype="float32")
        params[pre + "ln1.bias"] = np.zeros(h, dtype="float32")
        params[pre + "attn.qkv.weight"] = (rng.standard_normal((3 * h, h))
                                           .astype("float32") * 0.1)
        params[pre + "attn.qkv.bias"] = np.zeros(3 * h, dtype="float32")
        params[pre + "attn.proj.weight"] = (rng.standard_normal((h, h))
                                            .astype("float32") * 0.1)
        params[pre + "attn.proj.bias"] = np.zeros(h, dtype="float32")
        params[pre + "ln2.weight"] = np.ones(h, dtype="float32")
        params[pre + "ln2.bias"] = np.zeros(h, dtype="float32")
        params[pre + "mlp.fc1.weight"] = (rng.standard_normal((2 * h, h))
                                          .astype("float32") * 0.1)
        params[pre + "mlp.fc1.bias"] = np.zeros(2 * h, dtype="float32")
        params[pre + "mlp.fc2.weight"] = (rng.standard_normal((h, 2 * h))
                                          .astype("float32") * 0.1)
        params[pre + "mlp.fc2.bias"] = np.zeros(h, dtype="float32")
    vt = VisionTower(cfg, params)
    pix = np.zeros((3, S, S), dtype="float32")
    out = vt.forward(pix)
    assert out.shape == (n_p, h), out.shape
    assert np.isfinite(out).all()
    ok("视觉塔前向", True, f"({n_p}, {h})")


def test_projector():
    from acorn.vision import Projector
    import numpy as np
    feats = np.random.default_rng(1).standard_normal((5, 8)).astype("float32")
    p_lin = Projector({"kind": "linear"},
                      {"weight": np.random.default_rng(2).standard_normal(
                          (16, 8)).astype("float32") * 0.1})
    out = p_lin.forward(feats)
    assert out.shape == (5, 16), out.shape
    p_mlp = Projector({"kind": "mlp"}, {
        "fc1.weight": np.random.default_rng(3).standard_normal((16, 8)).astype("float32") * 0.1,
        "fc2.weight": np.random.default_rng(4).standard_normal((8, 16)).astype("float32") * 0.1})
    out2 = p_mlp.forward(feats)
    assert out2.shape == (5, 8), out2.shape
    ok("Projector(linear/mlp)", True)


def test_multimodal_end_to_end():
    """合成 .mm 旁挂 + 合成 LLM -> 图像 embedding 注入 -> LLM 前向。"""
    from acorn.vision import (VisionTower, Projector, MultimodalModel,
                               build_mm_config, save_mm_sidecar,
                               load_mm_sidecar)
    from acorn.llama import LlamaConfig, LlamaModel
    from acorn import pack as PK
    import numpy as np

    tmp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        ".tmp_mm_test")
    os.makedirs(tmp, exist_ok=True)
    try:
        # ---- 合成 LLM (2 层, d=16) ----
        V, d, L = 64, 16, 2
        cfg = LlamaConfig(vocab_size=V, hidden_size=d, num_hidden_layers=L,
                          num_attention_heads=2, num_key_value_heads=1,
                          intermediate_size=32, max_position_embeddings=256,
                          tie_word_embeddings=True)
        rng = np.random.default_rng(7)
        params = {}
        params["model.embed_tokens.weight"] = (rng.standard_normal((V, d))
                                               .astype("float32") * 0.1)
        dq = cfg.num_attention_heads * cfg.head_dim
        dk = cfg.num_key_value_heads * cfg.head_dim
        for i in range(L):
            pre = f"model.layers.{i}."
            params[pre + "input_layernorm.weight"] = np.ones(d, dtype="float32")
            params[pre + "post_attention_layernorm.weight"] = np.ones(d, dtype="float32")
            params[pre + "self_attn.qkv_proj.weight"] = (rng.standard_normal((dq + 2 * dk, d))
                                                          .astype("float32") * 0.1)
            params[pre + "self_attn.o_proj.weight"] = (rng.standard_normal((d, d))
                                                       .astype("float32") * 0.1)
            params[pre + "mlp.gate_up_proj.weight"] = (rng.standard_normal((2 * 32, d))
                                                       .astype("float32") * 0.1)
            params[pre + "mlp.down_proj.weight"] = (rng.standard_normal((d, 32))
                                                    .astype("float32") * 0.1)
        params["model.norm.weight"] = np.ones(d, dtype="float32")
        llm = LlamaModel(cfg, params, layout="hf")

        # ---- 合成视觉塔 + projector, 写入 .mm 旁挂 ----
        vcfg = _tiny_vision_cfg(patch=2, size=4, hidden=8, heads=2, layers=1)
        h = vcfg["hidden_size"]
        p, S = vcfg["patch_size"], vcfg["image_size"]
        n_p = (S // p) ** 2
        vp = {
            "patch_embed.weight": (rng.standard_normal((h, 3 * p * p))
                                   .astype("float32") * 0.1),
            "patch_embed.bias": np.zeros(h, dtype="float32"),
            "norm.weight": np.ones(h, dtype="float32"),
            "norm.bias": np.zeros(h, dtype="float32"),
        }
        vp["blocks.0.ln1.weight"] = np.ones(h, dtype="float32")
        vp["blocks.0.ln1.bias"] = np.zeros(h, dtype="float32")
        vp["blocks.0.attn.qkv.weight"] = (rng.standard_normal((3 * h, h))
                                           .astype("float32") * 0.1)
        vp["blocks.0.attn.qkv.bias"] = np.zeros(3 * h, dtype="float32")
        vp["blocks.0.attn.proj.weight"] = (rng.standard_normal((h, h))
                                           .astype("float32") * 0.1)
        vp["blocks.0.attn.proj.bias"] = np.zeros(h, dtype="float32")
        vp["blocks.0.ln2.weight"] = np.ones(h, dtype="float32")
        vp["blocks.0.ln2.bias"] = np.zeros(h, dtype="float32")
        vp["blocks.0.mlp.fc1.weight"] = (rng.standard_normal((2 * h, h))
                                         .astype("float32") * 0.1)
        vp["blocks.0.mlp.fc1.bias"] = np.zeros(2 * h, dtype="float32")
        vp["blocks.0.mlp.fc2.weight"] = (rng.standard_normal((h, 2 * h))
                                         .astype("float32") * 0.1)
        vp["blocks.0.mlp.fc2.bias"] = np.zeros(h, dtype="float32")
        pp = {"weight": (rng.standard_normal((d, h)).astype("float32") * 0.1)}

        specs = []
        for name, arr in list(vp.items()) + list(pp.items()):
            specs.append({"name": name, "dtype": "fp32",
                          "shape": list(arr.shape), "data": arr.tobytes(),
                          "scales": None})
        mm_cfg = build_mm_config(vcfg, {"kind": "linear"}, image_token="<image>")
        mm_path = os.path.join(tmp, "tiny.mm")
        save_mm_sidecar(mm_path, mm_cfg, specs)
        cfg2, params2 = load_mm_sidecar(mm_path)
        vt = VisionTower(cfg2["vision"], params2)
        pr = Projector(cfg2["projector"], params2)
        mm = MultimodalModel(llm, vt, pr, image_token_id=63,
                             select=cfg2.get("select", "all"),
                             image_token_text=cfg2.get("image_token", "<image>"))

        # ---- 编码图像 ----
        W, H = 6, 6
        px = [[(30 * (x + y) % 256, 60, 200) for x in range(W)] for y in range(H)]
        emb = mm.encode_image(make_png(W, H, px))
        assert emb.shape == (n_p, d), emb.shape
        assert np.isfinite(emb).all()
        ok("图像 -> embedding", True, f"{emb.shape}")

        # ---- 占位展开 ----
        ids = [1, 2, 63, 3]
        exp = mm.expand_placeholders(ids, 63, [n_p])
        assert exp.count(63) == n_p and len(exp) == len(ids) - 1 + n_p
        ok("占位展开(1 -> N)", True, f"(N={n_p})")

        # ---- 注入前向: 图像位置的 embedding 必须真的被替换 ----
        mm.set_image(make_png(W, H, px))
        lg1, _ = mm.forward(list(exp))
        # 对照: 不注入(用普通 embed)的前向
        lg2, _ = llm.forward(list(exp))
        assert np.isfinite(lg1).all()
        assert not np.allclose(lg1, lg2), "注入前后 logits 应不同"
        ok("图像 embedding 注入 LLM", True)

        # ---- 反向: 换一个像素, embedding 必须变 ----
        px2 = [[(1, 2, 3) for _ in range(W)] for _ in range(H)]
        mm.clear_images()
        e1 = mm.encode_image(make_png(W, H, px))
        e2 = mm.encode_image(make_png(W, H, px2))
        assert not np.allclose(e1, e2), "不同图像应产生不同 embedding"
        ok("不同图像 -> 不同 embedding", True)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_session_with_image():
    """ChatSession: add_image + 文本同轮 -> 图像占位进入序列。"""
    from acorn.llama import LlamaConfig, LlamaModel
    from acorn.vision import (VisionTower, Projector, MultimodalModel)
    from acorn.session import ChatSession
    import numpy as np

    class _Tok:
        special = {"<|im_start|>": 1, "<|im_end|>": 2, "<image>": 3}
        vocab = {}
        def encode(self, text, allow_special=False):
            out = []
            for tok in ["<|im_start|>", "user", "<image>", "hi", "<|im_end|>"]:
                if tok in text:
                    out.append(self.special.get(tok, 4))
            return out or [4]
        def decode(self, ids):
            return "".join(str(i) for i in ids)

    V, d, L = 32, 8, 1
    cfg = LlamaConfig(vocab_size=V, hidden_size=d, num_hidden_layers=L,
                      num_attention_heads=2, num_key_value_heads=1,
                      intermediate_size=16, max_position_embeddings=128,
                      tie_word_embeddings=True)
    rng = np.random.default_rng(3)
    dq2 = cfg.num_attention_heads * cfg.head_dim
    dk2 = cfg.num_key_value_heads * cfg.head_dim
    params = {
        "model.embed_tokens.weight": (rng.standard_normal((V, d)).astype("float32") * 0.1),
        "model.norm.weight": np.ones(d, dtype="float32"),
        "model.layers.0.input_layernorm.weight": np.ones(d, dtype="float32"),
        "model.layers.0.post_attention_layernorm.weight": np.ones(d, dtype="float32"),
        "model.layers.0.self_attn.qkv_proj.weight": (rng.standard_normal((dq2 + 2 * dk2, d)).astype("float32") * 0.1),
        "model.layers.0.self_attn.o_proj.weight": (rng.standard_normal((d, d)).astype("float32") * 0.1),
        "model.layers.0.mlp.gate_up_proj.weight": (rng.standard_normal((2 * 16, d)).astype("float32") * 0.1),
        "model.layers.0.mlp.down_proj.weight": (rng.standard_normal((d, 16)).astype("float32") * 0.1),
    }
    llm = LlamaModel(cfg, params, layout="hf")

    vcfg = _tiny_vision_cfg(patch=2, size=4, hidden=8, heads=2, layers=1)
    h = vcfg["hidden_size"]
    vp = {
        "patch_embed.weight": (rng.standard_normal((h, 3 * 4)).astype("float32") * 0.1),
        "blocks.0.ln1.weight": np.ones(h, dtype="float32"),
        "blocks.0.ln1.bias": np.zeros(h, dtype="float32"),
        "blocks.0.attn.qkv.weight": (rng.standard_normal((3 * h, h)).astype("float32") * 0.1),
        "blocks.0.attn.qkv.bias": np.zeros(3 * h, dtype="float32"),
        "blocks.0.attn.proj.weight": (rng.standard_normal((h, h)).astype("float32") * 0.1),
        "blocks.0.attn.proj.bias": np.zeros(h, dtype="float32"),
        "blocks.0.ln2.weight": np.ones(h, dtype="float32"),
        "blocks.0.ln2.bias": np.zeros(h, dtype="float32"),
        "blocks.0.mlp.fc1.weight": (rng.standard_normal((2 * h, h)).astype("float32") * 0.1),
        "blocks.0.mlp.fc1.bias": np.zeros(2 * h, dtype="float32"),
        "blocks.0.mlp.fc2.weight": (rng.standard_normal((h, 2 * h)).astype("float32") * 0.1),
        "blocks.0.mlp.fc2.bias": np.zeros(h, dtype="float32"),
        "norm.weight": np.ones(h, dtype="float32"),
        "norm.bias": np.zeros(h, dtype="float32"),
    }
    vt = VisionTower(vcfg, vp)
    pr = Projector({"kind": "linear"},
                   {"weight": (rng.standard_normal((d, h)).astype("float32") * 0.1)})
    mm = MultimodalModel(llm, vt, pr, image_token_id=3)

    class _M:
        tokenizer = _Tok()
        mm = None
    _M.mm = mm
    sess = ChatSession(_M())
    W = H = 6
    px = [[(9, 9, 9) for _ in range(W)] for _ in range(H)]
    sess.add_image(make_png(W, H, px))
    # send() 是生成器(内部 yield): 迭代消费, 结果看 last_stats
    out = list(sess.send("看这张图", max_tokens=4, temperature=0.0, stream=False))
    stats = sess.last_stats
    assert stats["tokens"] >= 1, stats
    ok("ChatSession 图像注入", True, f"(tokens={stats['tokens']})")


def test_server_content_split():
    """服务端: OpenAI 多模态 content([{type:text|image_url}]) 的解析。"""
    from acorn.server import _split_content, _load_image_bytes
    import base64
    # 文本
    t, imgs = _split_content("hello")
    assert t == "hello" and imgs == []
    # 文本 + 图片(data URI)
    W = H = 4
    px = [[(1, 2, 3) for _ in range(W)] for _ in range(H)]
    png = make_png(W, H, px)
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    t, imgs = _split_content([
        {"type": "text", "text": "这是什么?"},
        {"type": "image_url", "image_url": {"url": uri}},
    ])
    assert t == "这是什么?" and len(imgs) == 1
    raw = _load_image_bytes(imgs[0])
    assert raw == png, "data URI 解码字节应一致"
    ok("服务端多模态 content 解析", True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.19 多模态管线自测")
    test_png_decode()
    test_preprocess()
    test_vision_tower()
    test_projector()
    test_multimodal_end_to_end()
    test_session_with_image()
    test_server_content_split()
    print(f"\n全部通过 ({PASS} 项)")
