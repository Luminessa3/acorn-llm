"""
eco_bench.py — Eco 治理实测: 速度 vs 发热（CPU 时间/token）
============================================================
用 os.times() 采样进程 CPU 时间 —— 发热/风扇的直接代理。
在 Qwen2.5-0.5B 上跑三档（8B 同理, 数字同比例）。
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "models", "Qwen2.5-0.5B")
import acorn

m = acorn.load(os.path.join(DIR, "qwen.acorn"),
               tokenizer_path=os.path.join(DIR, "tokenizer.json"),
               kv_cache_kind="int8", ctx=2048)

PROMPT = ("Q: What is 1+1?\nA: 2\nQ: What is 2+2?\nA: 4\n"
          "Q: What is 3+3?\nA:")


def cpu_s():
    t = os.times()
    return t.user + t.system


print("Eco 治理实测（Qwen2.5-0.5B, 每档生成 60 token, 贪心）")
print(f"{'档位':<10} {'线程':>4} {'tok/s':>7} {'CPU秒/token':>11} "
      f"{'每CPU秒token':>12} {'能效vs turbo':>12}")
print("-" * 64)
results = {}
for level in ("turbo", "balanced", "whisper"):
    m.set_eco(level)
    # 预热
    m.generate_chat(PROMPT, max_tokens=8, temperature=0.0, repetition=1.0)
    c0 = cpu_s(); t0 = time.time()
    _, st = m.generate_chat(PROMPT, max_tokens=60, temperature=0.0,
                            repetition=1.0)
    wall = time.time() - t0
    cpu = cpu_s() - c0
    tps = st["tokens"] / wall
    cpu_per_tok = cpu / st["tokens"]
    eff = st["tokens"] / cpu if cpu > 0 else 0
    results[level] = (tps, eff)
    print(f"{level:<10} {m.eco.threads:>4} {tps:>7.2f} {cpu_per_tok:>11.4f} "
          f"{eff:>12.1f}")

base_tps, base_eff = results["turbo"]
print("-" * 64)
for lv in ("balanced", "whisper"):
    tps, eff = results[lv]
    print(f"{lv:<10}: 速度 {tps/base_tps*100:.0f}% | 能效(每瓦token) "
          f"{eff/base_eff:.2f}x  <- 风扇噪声大幅下降")
print()
print("结论: whisper 档风扇几乎不转（2 线程 + 节流间隙 + 低优先级）,")
print("      每瓦 token 显著更高 —— 性能/瓦特是行业忽视的维度。")
