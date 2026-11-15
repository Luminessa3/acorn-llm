"""
run_qwen3.py — Qwen3-8B 上 Acorn（8B 级真实模型）
===================================================
链路: 5 分片 safetensors(16.4GB bf16) --流式转换(峰值<1GB RAM)--> INT4 .acorn(~4.5GB)
      --> 压缩态常驻 + KV int8 + 投机解码 --> 真实对话

硬件背景: 16.5GB RAM / 16 核 CPU / 无 GPU —— 常规框架(PyTorch)连加载都做不到,
Acorn 用流式转换 + INT4 压缩态把它装进来了。
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "models", "Qwen3-8B")
OUT = os.path.join(DIR, "qwen3.acorn")

import acorn
from acorn import llama as llama_mod

CFG = llama_mod.LlamaConfig(
    vocab_size=151936, hidden_size=4096, num_hidden_layers=36,
    num_attention_heads=32, num_key_value_heads=8,
    intermediate_size=12288, rope_theta=1000000.0,
    max_position_embeddings=2048, tie_word_embeddings=False,
    qk_norm=True)


def main():
    # ---- 1) 流式分片转换（RAM 峰值 ≈ 单张量） ----
    if not os.path.exists(OUT):
        print("=" * 66)
        print(" [1/3] 流式转换 Qwen3-8B: 5 分片 bf16(16.4GB) -> INT4 .acorn")
        t0 = time.time()
        from acorn.shard import convert_sharded
        convert_sharded(DIR, OUT, CFG)
        print(f"       耗时 {time.time()-t0:.0f}s | 产物 "
              f"{os.path.getsize(OUT)/1e9:.2f} GB")

    # ---- 2) 加载 ----
    print("=" * 66)
    print(" [2/3] 加载（INT4 压缩态 + KV int8, ctx=2048）")
    t0 = time.time()
    m = acorn.load(OUT, tokenizer_path=os.path.join(DIR, "tokenizer.json"),
                   kv_cache_kind="int8", ctx=2048)
    print(f"       加载 {time.time()-t0:.1f}s | 常驻权重 "
          f"{m.resident_bytes()/1e9:.2f} GB（fp32 等价 "
          f"{m.resident_bytes()/0.5*4/1e9:.0f} GB）")

    # ---- 3) 对话 ----
    print("=" * 66)
    print(" [3/3] Qwen3-8B 对话（ChatML + 重复惩罚 + 投机解码）")
    prompts = [
        ("用一句话解释量子纠缠", False),
        ("Write a Python function to check if a number is prime", False),
        ("Q: 1+1=?\nA: 2\nQ: 2+2=?\nA: 4\nQ: 3+3=?\nA:", True),
    ]
    for q, spec in prompts:
        t0 = time.time()
        text, st = m.generate_chat(q, max_tokens=64, temperature=0.0,
                                   repetition=1.05, speculative=spec,
                                   max_draft=4)
        print(f"\n  Q: {q}")
        print(f"  A: {text.strip()[:200]}")
        print(f"  ({st['tokens']} tok, {st['tok_per_s']:.2f} tok/s, "
              f"接受 {st['accept_rate']:.2f} tok/前向)")

    print("\n" + "=" * 66)
    print(" 16.5GB RAM / 无 GPU 的机器上跑 8B 模型 —— 常规路径不可能,")
    print(" 流式转换 + INT4 压缩态 + KV int8 让它成立了。")


if __name__ == "__main__":
    main()
