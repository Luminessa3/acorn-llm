"""
run_qwen.py — 真实预训练模型端到端（Acorn 的"登月"验证）
==========================================================
用 Acorn 完整流水线跑一个真实发布的大语言模型:

  Qwen2.5-0.5B-Instruct (Apache-2.0, 阿里通义千问)
  0.49B 参数 | 24 层 | d=896 | GQA 14:2 | V=151936 | rope_theta=1e6

  safetensors(988MB bf16) -> INT4 .acorn (~280MB) -> 真实文本生成

这条链路上的每一环（safetensors 读取/LLaMA 架构/BPE/转换器/内核/采样）
都是本项目自己实现的，零外部框架依赖。
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "models", "Qwen2.5-0.5B")
ST_PATH = os.path.join(MODEL_DIR, "model.safetensors")
TOK_PATH = os.path.join(MODEL_DIR, "tokenizer.json")
OUT_PATH = os.path.join(MODEL_DIR, "qwen.acorn")


def main():
    import numpy as np
    import acorn
    from acorn import llama as llama_mod
    from acorn import safetensors as st

    # ---- 1) 转换（若已转换则跳过） ----
    if not os.path.exists(OUT_PATH):
        print("=" * 66)
        print(" [1/3] 转换 Qwen2.5-0.5B: safetensors(988MB bf16) -> INT4 .acorn")
        t0 = time.time()
        names = st.list_tensors(ST_PATH)
        print(f"       张量 {len(names)} 个")
        cfg = llama_mod.LlamaConfig(
            vocab_size=151936, hidden_size=896, num_hidden_layers=24,
            num_attention_heads=14, num_key_value_heads=2,
            intermediate_size=4864, rope_theta=1000000.0,
            max_position_embeddings=2048, tie_word_embeddings=True)
        llama_mod.convert_safetensors(ST_PATH, OUT_PATH, cfg, quantize=True)
        dt = time.time() - t0
        sz = os.path.getsize(OUT_PATH)
        print(f"       转换耗时 {dt:.0f}s | 产物 {sz/1e6:.0f} MB "
              f"(原文件 {os.path.getsize(ST_PATH)/1e6:.0f} MB 的 {sz/os.path.getsize(ST_PATH):.0%})")
    else:
        print(" [1/3] 已转换，跳过")

    # ---- 2) 加载 ----
    print("=" * 66)
    print(" [2/3] 加载（int4 压缩态常驻 + KV int8）")
    t0 = time.time()
    model = acorn.load(OUT_PATH, tokenizer_path=TOK_PATH,
                       kv_cache_kind="int8", ctx=2048)
    print(f"       加载 {time.time()-t0:.1f}s | 常驻权重 "
          f"{model.resident_bytes()/1e6:.0f} MB (0.5B 参数 @ 0.5B/参数)")

    # ---- 3) 生成 ----
    print("=" * 66)
    print(" [3/3] 真实文本生成")

    prompts = [
        "The capital of France is",
        "人工智能的未来",
        "def hello_world():",
    ]
    for prompt in prompts:
        tok = model.tokenizer
        ids = tok.encode(prompt)
        t0 = time.time()
        out_ids = model.generate(prompt, max_tokens=40, temperature=0.7,
                                 top_k=40, top_p=0.9, seed=42)
        dt = time.time() - t0
        text = tok.decode(out_ids)
        gen_n = len(out_ids) - len(ids)
        print(f"\n  prompt> {prompt}")
        print(f"  output> {text!r}")
        print(f"  ({gen_n} tokens in {dt:.1f}s = {gen_n/dt:.1f} tok/s)")

    print("\n" + "=" * 66)
    print(" 全链路零外部框架: safetensors 读取 / LLaMA 前向 / BPE 分词 /")
    print(" INT4 量化 / AVX2 内核 / KV int8 / 采样 —— 全部 Acorn 自研实现")


if __name__ == "__main__":
    main()
