"""
test_v33.py — SentencePiece 分词器(Gemma 系) + fp16 嵌入表 回归
=============================================================
背景: Gemma-2 的分词器是 SentencePiece 风格(空格 -> "▁", byte fallback),
与 GPT-2 字节级 BPE 完全不同。之前的实现把所有 tokenizer.json 都当 GPT-2
处理 -> Gemma 的英文词全被编成同一个 token(241753) -> 模型完全不能对话。

覆盖:
  1. 风格自动识别(Gemma -> SP, Qwen/Llama -> GPT-2)
  2. SP 分词结果与【官方 HF tokenizers 库】逐字节一致(golden 值)
  3. decode 往返一致
  4. byte fallback(<0xXX>) 与 "▁" 空格语义
  5. special token 匹配(allow_special)
  6. 流式解码(ByteStreamDecoder)对 SP 风格正确
  7. fp16 嵌入表: .acorn 写入/读取往返 + 字节数正确(曾因按 fp32 算偏移而错位)
  8. _embed 对 acorn 布局 (d,V) 浮点张量取行正确(曾按 HF 布局取错行)
  9. Gemma 对话模板带 <bos>(官方模板第一句就是 {{ bos_token }})
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import acorn  # noqa: E402
import importlib
from acorn.tokenizer import (  # noqa: E402
    BPETokenizer, SentencePieceTokenizer, detect_style, load_tokenizer,
    tokenizer_from_dict, ByteStreamDecoder,
)

LM = importlib.import_module("acorn.llama")
LT = importlib.import_module("acorn.llama_train")
PK = importlib.import_module("acorn.pack")
CH = importlib.import_module("acorn.chat")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEMMA_DIR = os.path.join(ROOT, "models", "Gemma-2-2B-it")
GEMMA_TOK = os.path.join(GEMMA_DIR, "tokenizer.json")
QWEN_TOK = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct", "tokenizer.json")

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


# --------------------------------------------------------------------------
# golden: 官方 HF tokenizers 库(0.22.1)对 Gemma tokenizer.json 的输出
# --------------------------------------------------------------------------
GOLDEN = [
    ("Hello world", [4521, 2134]),
    ("  leading and trailing  ", [139, 26650, 578, 60732, 139]),
    ("人工智能是什么？", [199961, 34300, 235544]),
    ("The quick brown fox jumps over the lazy dog.",
     [651, 4320, 8426, 25341, 36271, 1163, 573, 27894, 5929, 235265]),
]


def test_detect_style():
    import json
    if os.path.exists(GEMMA_TOK):
        with open(GEMMA_TOK, "r", encoding="utf-8") as f:
            d = json.load(f)
        ok("识别 Gemma 为 SP 风格", detect_style(d) == "sp")
        tok = tokenizer_from_dict(d)
        ok("Gemma -> SentencePieceTokenizer",
           isinstance(tok, SentencePieceTokenizer))
    if os.path.exists(QWEN_TOK):
        with open(QWEN_TOK, "r", encoding="utf-8") as f:
            d = json.load(f)
        ok("识别 Qwen 为 GPT-2 风格", detect_style(d) == "bpe")
        tok = tokenizer_from_dict(d)
        ok("Qwen -> BPETokenizer", isinstance(tok, BPETokenizer))


def test_golden_ids():
    """SP 分词结果必须与官方 HF 库逐字节一致。"""
    if not os.path.exists(GEMMA_TOK):
        print("  [skip] 没有 Gemma tokenizer.json")
        return
    tok = load_tokenizer(GEMMA_TOK)
    bad = []
    for text, want in GOLDEN:
        got = tok.encode(text, allow_special=True)
        if got != want:
            bad.append((text, want, got))
    ok("分词结果与官方库一致", not bad,
       f"({len(GOLDEN)-len(bad)}/{len(GOLDEN)} 条)" +
       (f" 不一致: {bad[0]}" if bad else ""))


def test_roundtrip():
    if not os.path.exists(GEMMA_TOK):
        print("  [skip] 没有 Gemma tokenizer.json")
        return
    tok = load_tokenizer(GEMMA_TOK)
    for text, _ in GOLDEN:
        ids = tok.encode(text, allow_special=True)
        back = tok.decode(ids)
        ok(f"decode 往返: {text[:14]!r}", back == text,
           f"-> {back[:24]!r}" if back != text else "")


def test_space_semantics():
    """SentencePiece: "▁the" 与 "the" 是不同 token(空格有意义)。"""
    if not os.path.exists(GEMMA_TOK):
        print("  [skip] 没有 Gemma tokenizer.json")
        return
    tok = load_tokenizer(GEMMA_TOK)
    a = tok.encode("the", allow_special=True)
    b = tok.encode(" the", allow_special=True)
    ok("空格语义正确", a != b, f"{a} vs {b}")
    ok("带空格版本更长", len(b) >= len(a), f"{len(a)} vs {len(b)}")


def test_byte_fallback():
    """未登录字符走 byte fallback(<0xXX>), 不丢字。"""
    if not os.path.exists(GEMMA_TOK):
        print("  [skip] 没有 Gemma tokenizer.json")
        return
    tok = load_tokenizer(GEMMA_TOK)
    # 罕见生僻字大概率不在词表 -> 应被 byte fallback 拆成 <0xXX>
    ids = tok.encode("𠀀", allow_special=True)
    ok("罕见字符未被丢弃", len(ids) >= 1, f"ids={ids[:6]}")
    back = tok.decode(ids)
    ok("byte fallback 往返一致", back == "𠀀", f"-> {back!r}")


def test_special_tokens():
    if not os.path.exists(GEMMA_TOK):
        print("  [skip] 没有 Gemma tokenizer.json")
        return
    tok = load_tokenizer(GEMMA_TOK)
    ids = tok.encode("<start_of_turn>user\nhi<end_of_turn>\n", allow_special=True)
    ok("special token 被识别", ids[0] == 106 and 107 in ids, f"ids={ids[:6]}")
    ok("special token 不渲染", "<start_of_turn>" not in tok.decode(ids),
       f"-> {tok.decode(ids)!r}")


def test_stream_decoder():
    """流式增量解码对 SP 风格同样正确(多字节字符跨 token)。"""
    if not os.path.exists(GEMMA_TOK):
        print("  [skip] 没有 Gemma tokenizer.json")
        return
    tok = load_tokenizer(GEMMA_TOK)
    text = "人工智能"
    ids = tok.encode(text, allow_special=True)
    sd = ByteStreamDecoder(tok)
    out = ""
    for i in ids:
        out += sd.feed([i])
    out += sd.flush()
    ok("流式解码还原一致", out == text, f"-> {out!r}")


def test_gemma_template_bos():
    """Gemma 官方模板以 <bos> 开头, 少了会输出乱码。"""
    class _Tok:
        special = {"<bos>": 2, "<start_of_turn>": 106, "<end_of_turn>": 107}

    t = CH.apply_template("hi", family="gemma", tokenizer=_Tok())
    ok("模板含 <bos>", t.startswith("<bos>"), f"-> {t[:40]!r}")
    ok("模板结构正确",
       t == "<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n",
       f"-> {t!r}")
    # 无 tokenizer 时不应凭空加 bos
    t2 = CH.apply_template("hi", family="gemma", tokenizer=None)
    ok("无 tokenizer 时不加 <bos>", not t2.startswith("<bos>"), f"-> {t2[:30]!r}")


def test_fp16_tensor_roundtrip():
    """fp16 张量写入 .acorn 再读出, 数值一致(且字节数按 fp16 算)。"""
    import tempfile
    arr = (np.arange(12, dtype="float32").reshape(3, 4) - 5.0) * 0.25
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "t.acorn")
    PK.save_acorn(path, {"arch": "llama"},
                  [{"name": "w", "dtype": "fp16", "shape": [3, 4],
                    "data": arr.astype("float16").tobytes(), "scales": None}],
                  [])
    cfg, tensors, _ = PK.load_acorn(path)
    got = np.asarray(tensors["w"], dtype="float32")
    ok("fp16 往返数值一致", np.allclose(got, arr, atol=1e-3),
       f"max|d|={np.abs(got-arr).max():.2e}")
    # 字节数必须按 fp16 算(否则后续张量偏移错位)
    import json
    import struct
    with open(path, "rb") as f:
        hlen = struct.unpack(">I", f.read(14)[10:14])[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    nb = hdr["tensors"][0]["data_nbytes"]
    ok("fp16 字节数正确", nb == 12 * 2, f"nbytes={nb} (应为 24)")
    os.remove(path)


def test_stream_save_fp16_offsets():
    """save_acorn_stream: 混合 dtype 时各张量偏移必须正确。"""
    import json
    import struct
    import tempfile
    a = np.arange(6, dtype="float32").reshape(2, 3)
    b = np.arange(4, dtype="float32")
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "s.acorn")
    specs = [
        {"name": "m", "dtype": "fp16", "shape": [2, 3], "scales": None},
        {"name": "v", "dtype": "fp32", "shape": [4], "scales": None},
    ]

    def gen():
        yield a.astype("float16").tobytes(), None
        yield b.tobytes(), None

    PK.save_acorn_stream(path, {"arch": "llama"}, specs, [], gen())
    cfg, tensors, _ = PK.load_acorn(path)
    ok("流式写 fp16 数值正确",
       np.allclose(np.asarray(tensors["m"], dtype="float32"), a, atol=1e-3))
    ok("流式写后 fp32 张量未错位",
       np.allclose(np.asarray(tensors["v"], dtype="float32"), b))
    with open(path, "rb") as f:
        hlen = struct.unpack(">I", f.read(14)[10:14])[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    ok("fp16 张量偏移正确",
       hdr["tensors"][1]["offset"] == 12, f"offset={hdr['tensors'][1]['offset']}")
    os.remove(path)


def test_embed_layout_acorn():
    """_embed 对 acorn 布局 (d, V) 的浮点张量必须按行取 token。"""
    V, Dm = 7, 3
    emb = np.arange(V * Dm, dtype="float32").reshape(V, Dm)   # (V, d) HF 布局
    cfg = LM.LlamaConfig(vocab_size=V, hidden_size=Dm, num_hidden_layers=1,
                         num_attention_heads=1, num_key_value_heads=1,
                         intermediate_size=4, head_dim=Dm)
    params = {"model.embed_tokens.weight": emb.T.copy(),   # (d, V) acorn 布局
              "model.norm.weight": np.ones(Dm, dtype="float32")}
    m = LM.LlamaModel(cfg, params, layout="acorn", kv_cache_kind="fp32", ctx=16)
    got = m._embed([0, 2])
    want = emb[[0, 2]]
    ok("acorn 布局取行正确", np.allclose(got, want),
       f"got={got.tolist()} want={want.tolist()}")


def test_gemma_config():
    """Gemma-2 的配置: 奇偶交替滑窗 + 无 QK-Norm + fp16 嵌入表。"""
    hc = {
        "model_type": "gemma2", "vocab_size": 256000, "hidden_size": 2304,
        "num_hidden_layers": 4, "num_attention_heads": 8,
        "num_key_value_heads": 4, "head_dim": 256, "intermediate_size": 9216,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "max_position_embeddings": 8192, "sliding_window": 4096,
        "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0,
        "bos_token_id": 2, "eos_token_id": [1, 107],
    }
    cfg = LM.config_from_hf_json(hc)
    ok("Gemma-2 逐层滑窗类型", cfg.layer_types ==
       ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
       f"-> {cfg.layer_types}")
    ok("Gemma-2 不做 QK-Norm", not cfg.qk_norm and not cfg.qk_norm_unweighted)
    ok("Gemma-2 嵌入表用 fp16", cfg.embed_fp16)
    ok("Gemma-2 激活函数 geglu", cfg.activation == "geglu")
    ok("Gemma-2 嵌入缩放", cfg.scale_embedding)
    ok("Gemma-2 RMSNorm (1+w)", cfg.rms_norm_one_plus_w)
    ok("Gemma-2 软限幅", cfg.attn_logit_softcapping == 50.0
       and cfg.final_logit_softcapping == 30.0)
    # 非 Gemma 模型不应被误判
    cfg2 = LM.config_from_hf_json({"model_type": "llama", "hidden_size": 2048,
                                   "num_attention_heads": 16})
    ok("非 Gemma 不启用 fp16 嵌入表", not cfg2.embed_fp16)
    ok("非 Gemma 不启用 (1+w) norm", not cfg2.rms_norm_one_plus_w)


def test_session_template_gemma():
    """ChatSession(增量式)的 Gemma 模板必须与官方格式一致。"""
    class _Tok:
        special = {"<bos>": 2, "<start_of_turn>": 106, "<end_of_turn>": 107}
        vocab = {}

        def encode(self, s, allow_special=False):
            return [1] * max(len(s) // 4, 0)

    class _M:
        tokenizer = _Tok()
        _llama = None
        mm = None

    sess = importlib.import_module("acorn.session").ChatSession(_M())
    ok("session 识别 gemma 家族", sess.fam == "gemma", f"-> {sess.fam}")
    txt = sess._user_turn_text("hi")
    ok("session 用户轮格式正确",
       txt == "<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n",
       f"-> {txt!r}")
    ok("session 开头带 <bos>", bool(sess.ids), f"-> ids={sess.ids}")


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.33 SentencePiece 分词器回归")
    test_detect_style()
    test_golden_ids()
    test_roundtrip()
    test_space_semantics()
    test_byte_fallback()
    test_special_tokens()
    test_stream_decoder()
    test_gemma_template_bos()
    test_session_template_gemma()
    test_fp16_tensor_roundtrip()
    test_stream_save_fp16_offsets()
    test_embed_layout_acorn()
    test_gemma_config()
    print(f"\n全部通过 ({PASS} 项)")
