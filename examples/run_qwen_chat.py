"""
run_qwen_chat.py — 聪明度 + 速度 三模式对比
=============================================
模式 A: 裸续写（v0.5 之前的方式——严重偏离 Instruct 分布）
模式 B: ChatML + 重复惩罚 + 停止序列（聪明度修正）
模式 C: B + 投机解码（速度修正——打破串行墙）
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "models", "Qwen2.5-0.5B")
OUT = os.path.join(MODEL_DIR, "qwen.acorn")
TOK = os.path.join(MODEL_DIR, "tokenizer.json")

import acorn

m = acorn.load(OUT, tokenizer_path=TOK, kv_cache_kind="int8", ctx=2048)

questions = [
    "用一句话解释什么是人工智能",
    "Write a Python function to reverse a string",
    "1+1等于几？为什么？",
]

print("=" * 70)

# ---- 模式 A: 裸续写 ----
print(" [A] 裸续写（无模板/无惩罚）—— v0.5 之前的用法")
q = questions[0]
out = m.generate(q, max_tokens=48, temperature=0.7, top_k=40, top_p=0.9, seed=1)
text = m.tokenizer.decode(out)
print(f"  Q: {q}")
print(f"  A: {text!r}")

# ---- 模式 B: ChatML + 惩罚 ----
print("=" * 70)
print(" [B] ChatML 模板 + 重复惩罚 1.15 + 停止序列")
for q in questions:
    t0 = time.time()
    text, st = m.generate_chat(q, max_tokens=80, temperature=0.7, top_k=40,
                               top_p=0.9, repetition=1.15, seed=1)
    print(f"  Q: {q}")
    print(f"  A: {text.strip()[:160]}")
    print(f"  ({st['tokens']} tok, {st['tok_per_s']:.1f} tok/s, "
          f"{st['forwards']} 次前向)")
    print()

# ---- 模式 C: 投机解码 ----
print("=" * 70)
print(" [C] B + 投机解码（n-gram 草稿, max_draft=4）")
spec_friendly = [
    "Repeat after me: the quick brown fox. The quick brown fox",
    "1, 2, 3, 4, 5, 6, 7,",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) +",
]
for q in spec_friendly:
    t0 = time.time()
    text, st = m.generate_chat(q, max_tokens=60, temperature=0.0,
                               repetition=1.0, speculative=True, max_draft=4,
                               seed=1)
    print(f"  Q: {q!r}")
    print(f"  A: {text.strip()[:120]}")
    print(f"  ({st['tokens']} tok, {st['tok_per_s']:.1f} tok/s, "
          f"{st['forwards']} 次前向, 平均接受 {st['accept_rate']:.2f} tok/前向)")
    print()

print("=" * 70)
print(" 结论: ChatML 让 Instruct 模型回到训练分布（聪明度）; 投机解码")
print(" 让一次前向产出多个 token（打破串行墙——同样的带宽, 更多 token）")
