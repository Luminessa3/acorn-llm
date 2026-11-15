"""GPU int4 模型 vs CPU int4 模型：吞吐 + 数值一致性对比

用法（在仓库根目录执行）：
    python examples/bench_gpu_model.py
需要：已安装 acorn-llm[gpu]、models/Qwen2.5-0.5B 已转换。
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import acorn

D = os.environ.get("ACORN_MODEL_DIR", "models/Qwen2.5-0.5B/")

print("=== CPU (自研 AVX2 int4 内核) ===")
m1 = acorn.load(D + "qwen.acorn", tokenizer_path=D + "tokenizer.json",
                kv_cache_kind="int8", ctx=2048)
t, s = m1.generate_chat("1+1=?", max_tokens=20, temperature=0.0, repetition=1.0)
print(f"  {s['tok_per_s']:.1f} tok/s | {t.strip()[:30]!r}")

print("\n=== GPU (自研 CUDA int4 内核, NVRTC 运行时编译) ===")
m2 = acorn.load(D + "qwen.acorn", tokenizer_path=D + "tokenizer.json",
                ctx=2048, device="cuda", eco="turbo")
t, s = m2.generate_chat("1+1=?", max_tokens=20, temperature=0.0, repetition=1.0)
print(f"  {s['tok_per_s']:.1f} tok/s | {t.strip()[:30]!r}")

# 数值一致性: 同一 prompt 的 top-5
ids = m1.tokenizer.encode("The capital of France is", allow_special=True)
lg_cpu = np.asarray(m1.forward(ids))
lg_gpu = np.asarray(m2.forward(ids))
rel = float(np.abs(lg_cpu - lg_gpu).max() / (np.abs(lg_cpu).max() + 1e-12))
top_cpu = [m1.tokenizer.decode([int(t)]) for t in np.argsort(lg_cpu)[::-1][:5]]
top_gpu = [m2.tokenizer.decode([int(t)]) for t in np.argsort(lg_gpu)[::-1][:5]]
print(f"\n数值一致性: rel={rel:.4f}")
print(f"  CPU top5: {top_cpu}")
print(f"  GPU top5: {top_gpu}")
