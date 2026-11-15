"""
hello_acorn.py — Acorn v0.2 全链路演示
=========================================
一条命令体验完整闭环:
    训练(RoPE+余弦调度) -> 生成 -> INT4 量化打包 -> 存盘 -> 加载 ->
    流式生成 -> KV Cache 基准 -> LoRA 微调(冻结基座) -> 合并 -> 再打包

用法:
    python examples/hello_acorn.py             # 默认 200 步（NumPy 约 1 分钟）
    set ACORN_STEPS=80 && python examples/hello_acorn.py
"""
import os
import sys
import time

try:  # Windows 控制台 UTF-8 保护
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import lora  # noqa: E402

BANNER = r"""
      _
   .-'-'-.      Acorn Framework  [v%s]
  /_______\     Big models. Tiny footprint.
  \       /     -- 把大模型装进口口袋
   \     /
    |   |
    '---'
""" % acorn.__version__

# LoRA 微调语料：与基座语料不同，演示"迁移到新知识"
LORA_CORPUS = (
    "LoRA tunes giants with tiny adapters. "
    "Freeze the base, train the seed, merge and run. "
) * 10


def main():
    steps = int(os.environ.get("ACORN_STEPS", "200"))
    print(BANNER)
    print("=" * 66)

    # [1/7] 训练 ------------------------------------------------------
    print(f" [1/7] 训练 TinyGPT (RoPE + warmup/cosine, {steps} 步)")
    t0 = time.time()
    model = acorn.train(steps=steps)
    train_s = time.time() - t0
    print(f"       参数量 {model.num_params():,} | 训练耗时 {train_s:.1f}s")

    # [2/7] 原始模型生成 ----------------------------------------------
    prompt = "Acorn: "
    print("=" * 66)
    print(f" [2/7] 原始(fp)模型生成  prompt={prompt!r}")
    fp_model = acorn.AcornModel(model.config, {k: v.data for k, v in model.params.items()},
                                model.itos)
    text_fp = fp_model.generate(prompt, max_tokens=90, temperature=0.7, top_k=4, seed=7)
    print(f"       > {text_fp!r}")

    # [3/7] INT4 量化打包 ---------------------------------------------
    print("=" * 66)
    print(" [3/7] INT4 逐通道量化 -> hello.acorn")
    stats = acorn.pack(model, "hello.acorn")

    # [4/7] 加载 + 流式生成 --------------------------------------------
    print("=" * 66)
    print(" [4/7] 加载量化模型，流式生成（KV Cache + top-p）")
    q_model = acorn.load("hello.acorn")
    stream_parts = []
    for chunk in q_model.generate_stream(prompt, max_tokens=90, temperature=0.7,
                                         top_k=4, top_p=0.95, seed=7):
        stream_parts.append(chunk)
    print(f"       > {''.join(stream_parts)!r}")
    st = q_model.last_stats
    print(f"       decode {st['decode_tok_per_s']:.0f} tok/s (KV Cache)")

    # [5/7] KV Cache 基准 ----------------------------------------------
    print("=" * 66)
    print(" [5/7] 性能基准")
    acorn.bench(q_model, gen_tokens=64)

    # [6/7] LoRA 微调 ---------------------------------------------------
    print("=" * 66)
    print(" [6/7] LoRA 微调：冻结基座，只训练适配器（新语料）")
    base = acorn.to_trainable(acorn.load("hello.acorn"))
    lora.inject_lora(base, rank=8)
    ls = lora.stats(base)
    print(f"       rank={ls['rank']} | 可训练 {ls['lora_params']:,} / "
          f"{ls['base_params']:,} 参数 ({ls['trainable_ratio']:.1%})")
    tuned = acorn.train(model=base, corpus=LORA_CORPUS, steps=150)
    tuned_model = acorn.AcornModel(
        tuned.config, {k: v.data for k, v in tuned.params.items()}, tuned.itos)
    print("       （推理路径不含 adapter，效果在 merge 后体现 —— 见下一步）")

    # [7/7] 合并 + 再打包 -------------------------------------------------
    print("=" * 66)
    print(" [7/7] merge_lora -> 合并回稠密权重 -> 再打包（INT4）")
    print(f"       基座(未合并) > {tuned_model.generate('LoRA tunes ', 60, 0.7, 4, seed=9)!r}"
          "   <- 仍是旧知识")
    lora.merge_lora(tuned)
    merged_fp = acorn.AcornModel(
        tuned.config, {k: v.data for k, v in tuned.params.items()}, tuned.itos)
    print(f"       合并后(fp)  > {merged_fp.generate('LoRA tunes ', 60, 0.7, 4, seed=9)!r}"
          "   <- 新知识注入")
    stats2 = acorn.pack(tuned, "hello_lora.acorn", verbose=False)
    final = acorn.load("hello_lora.acorn")
    print(f"       合并+INT4   > {final.generate('LoRA tunes ', 60, 0.7, 4, seed=9)!r}")
    print(f"       合并模型体积: {stats2['file_bytes']/1024:.1f} KB "
          f"({stats2['ratio']:.2f}x 压缩)")

    # 汇总 --------------------------------------------------------------
    print("=" * 66)
    print(" 汇总")
    print(f"   基座参数     : {stats['n_params']:,}")
    print(f"   基座 .acorn  : {stats['file_bytes']/1024:8.1f} KB ({stats['ratio']:.2f}x)")
    print(f"   LoRA 可训练  : {ls['lora_params']:,} ({ls['trainable_ratio']:.1%} of base)")
    print(f"   内核后端     : {'numpy' if acorn._ops.HAS_NUMPY else 'pure-python'}")
    print("=" * 66)
    print(" CLI: python -m acorn train|run|bench|lora --help")
    print(" 下一步 M1: 真实 7B 权重转换 + 层流式加载 —— 见 RUNTIME_PLAN.md")


if __name__ == "__main__":
    main()
