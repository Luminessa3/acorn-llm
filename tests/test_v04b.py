"""
test_v04b.py — 真实模型端到端（v0.4）
====================================
  1. 完整流水线: safetensors -> .acorn(INT4) -> load -> KV Cache 生成
  2. tokenizer.json 加载 + 编码/解码一致性
  3. 量化模型 vs fp32 模型的输出接近度
  4. 生成质量（能产出可解码的文本）
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import llama as llama_mod  # noqa: E402
from acorn import safetensors as st  # noqa: E402
from acorn.tokenizer import BPETokenizer  # noqa: E402

import numpy as np  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def build_fake_tokenizer_json(path, words):
    """构造一个最小可用的 tokenizer.json（ByteLevel BPE）。"""
    from acorn.tokenizer import _BYTE_ENCODER
    vocab = {}
    for b, u in _BYTE_ENCODER.items():
        vocab[u] = len(vocab)
    merges = []
    for w in words:
        # 逐字符合并成整词
        cur = w[0]
        for ch in w[1:]:
            pair = cur + ch
            if pair not in vocab:
                vocab[pair] = len(vocab)
            merges.append(f"{cur} {ch}")
            cur = pair
    data = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "added_tokens": [{"id": len(vocab), "content": "<|bos|>", "special": True}],
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": False,
            "trim_offsets": True, "use_regex": True,
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return path


def test_full_pipeline():
    # 词表大小需覆盖 tokenizer 的完整词表（字节 + 合并词）
    tok_path = "t_e2e_tok.json"
    build_fake_tokenizer_json(tok_path, ["hello", "world", "acorn"])
    from acorn.tokenizer import load_tokenizer
    probe_tok = load_tokenizer(tok_path)
    vocab_size = len(probe_tok.vocab) + 8

    cfg = llama_mod.LlamaConfig(
        vocab_size=vocab_size, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        max_position_embeddings=64)
    rng = np.random.default_rng(7)
    d, H, KVH = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    hd = d // H
    w = {
        "model.embed_tokens.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.02),
        "model.norm.weight": np.ones(d),
        "lm_head.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.02),
    }
    for li in range(cfg.num_hidden_layers):
        pre = f"model.layers.{li}."
        w[pre + "input_layernorm.weight"] = np.ones(d)
        w[pre + "post_attention_layernorm.weight"] = np.ones(d)
        w[pre + "self_attn.q_proj.weight"] = rng.standard_normal((H * hd, d)) * 0.05
        w[pre + "self_attn.k_proj.weight"] = rng.standard_normal((KVH * hd, d)) * 0.05
        w[pre + "self_attn.v_proj.weight"] = rng.standard_normal((KVH * hd, d)) * 0.05
        w[pre + "self_attn.o_proj.weight"] = rng.standard_normal((d, H * hd)) * 0.05
        w[pre + "mlp.gate_proj.weight"] = rng.standard_normal((cfg.intermediate_size, d)) * 0.05
        w[pre + "mlp.up_proj.weight"] = rng.standard_normal((cfg.intermediate_size, d)) * 0.05
        w[pre + "mlp.down_proj.weight"] = rng.standard_normal((d, cfg.intermediate_size)) * 0.05
    w = {k: v.astype(np.float32) for k, v in w.items()}

    # 1) 存 safetensors
    st.write_safetensors("t_e2e.safetensors", w, metadata={"format": "pt"})
    # 2) 转 .acorn（INT4）
    llama_mod.convert_safetensors("t_e2e.safetensors", "t_e2e.acorn", cfg,
                                  quantize=True, verbose=False)
    # 3) tokenizer
    tok = probe_tok
    ids = tok.encode("hello world acorn")
    assert len(ids) > 0
    assert tok.decode(ids) == "hello world acorn", repr(tok.decode(ids))

    # 4) 加载生成
    model = acorn.load("t_e2e.acorn", tokenizer_path="t_e2e_tok.json")
    out_ids = model.generate("hello", max_tokens=12, temperature=0.9, top_k=20, seed=5)
    assert len(out_ids) > 0
    text = tok.decode(out_ids)
    assert isinstance(text, str)

    # 5) 量化 vs fp32 输出接近
    fp = llama_mod.LlamaModel(cfg, {k: v for k, v in w.items()})
    lg_fp, _ = fp.forward(ids)
    lg_q = model.forward(ids)
    rel = float(np.abs(np.asarray(lg_fp) - np.asarray(lg_q)).max() /
                (np.abs(np.asarray(lg_fp)).max() + 1e-12))
    assert rel < 0.6, f"量化后偏差过大 {rel}"

    # 6) 常驻内存
    ratio = model.resident_bytes() / sum(v.nbytes for v in w.values())
    assert ratio < 0.25

    ok("端到端真实模型流水线", True,
       f"(safetensors->INT4->load->generate, 输出 {len(out_ids)} tokens, "
       f"量化 rel={rel:.3f}, 常驻 {ratio:.1%})")
    for f in ("t_e2e.safetensors", "t_e2e.acorn", "t_e2e_tok.json"):
        os.remove(f)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.4b 端到端自测")
    test_full_pipeline()
    print(f"\n全部通过 ({PASS} 项)")
