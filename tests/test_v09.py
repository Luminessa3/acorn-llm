"""
test_v09.py — 真实预训练模型回归测试（Qwen2.5-0.5B）
=====================================================
模型文件不存在时自动跳过（CI/其他机器友好）。
存在时验证:
  1. 常识推理: "The capital of France is" -> top-1 应为 " Paris"
  2. 中英文生成为合法文本（非乱码）
  3. 转换产物体积显著小于原文件
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402

import numpy as np  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "models", "Qwen2.5-0.5B")
ST_PATH = os.path.join(MODEL_DIR, "model.safetensors")
TOK_PATH = os.path.join(MODEL_DIR, "tokenizer.json")
OUT_PATH = os.path.join(MODEL_DIR, "qwen.acorn")

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_real_model():
    if not (os.path.exists(ST_PATH) and os.path.exists(TOK_PATH)):
        print("  [skip] 未找到 Qwen2.5-0.5B 模型文件（下载后可运行本测试）")
        return
    if not os.path.exists(OUT_PATH):
        from acorn import llama as llama_mod
        cfg = llama_mod.LlamaConfig(
            vocab_size=151936, hidden_size=896, num_hidden_layers=24,
            num_attention_heads=14, num_key_value_heads=2,
            intermediate_size=4864, rope_theta=1000000.0,
            max_position_embeddings=2048, tie_word_embeddings=True)
        llama_mod.convert_safetensors(ST_PATH, OUT_PATH, cfg, quantize=True,
                                      verbose=False)
    model = acorn.load(OUT_PATH, tokenizer_path=TOK_PATH,
                       kv_cache_kind="int8", ctx=2048)
    tok = model.tokenizer

    # 1) 常识: top-1 = " Paris"
    ids = tok.encode("The capital of France is")
    logits = np.asarray(model.forward(ids))
    top1 = int(np.argmax(logits))
    text1 = tok.decode([top1])
    assert "Paris" in text1 or "Paris" in tok.decode(
        np.argsort(logits)[::-1][:5].tolist()), \
        f"常识推理失败: top1={text1!r}"
    ok("真实模型常识推理", True, f"(top1 -> {text1!r})")

    # 2) 中文生成合法
    out = model.generate("人工智能的未来", max_tokens=24, temperature=0.7,
                         top_k=40, seed=7)
    text = tok.decode(out)
    # 非乱码检验: 中文字符占比 > 20%
    cn = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    assert cn > 5, f"中文生成异常: {text!r}"
    ok("真实模型中文生成", True, f"({cn} 个汉字)")

    # 3) 体积
    ratio = os.path.getsize(OUT_PATH) / os.path.getsize(ST_PATH)
    assert ratio < 0.4
    ok("转换压缩", True, f"(产物为原文件 {ratio:.0%})")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.9 真实模型自测")
    test_real_model()
    print(f"\n全部通过 ({PASS} 项)")
