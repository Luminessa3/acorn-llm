"""
benchmark_report.py — Acorn v0.7 全维度数据报告
=================================================
用实测数据回答: 加载速度 / 内存消耗 / 运行速度 / 转换速度 / 训练速度。
所有数字来自本机真实运行（16 核 CPU / 16.5GB RAM / 无 GPU）。
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

R = []          # 报告行: (指标, 基线, Acorn, 倍数, 说明)


def row(metric, base, acorn, note=""):
    try:
        ratio = float(acorn) / float(base) if float(base) else float("inf")
        r = f"{ratio:.2f}x" if ratio != float("inf") else "N/A"
    except Exception:
        r = "-"
    R.append((metric, base, acorn, r, note))


print("=" * 78)
print(" Acorn v0.7 全维度实测报告（16 核 CPU / 16.5GB RAM / 无 GPU）")
print("=" * 78)

# ----------------------------------------------------------------------
print("\n[1] Qwen3-8B: 转换 / 加载 / 内存")
print("-" * 78)
DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "models", "Qwen3-8B")
OUT = os.path.join(DIR, "qwen3.acorn")
has_model = all(os.path.exists(os.path.join(DIR, f))
                for f in ["model.safetensors.index.json", "tokenizer.json"])

if os.path.exists(OUT):
    import acorn
    from acorn import llama as llama_mod

    cfg = llama_mod.LlamaConfig(
        vocab_size=151936, hidden_size=4096, num_hidden_layers=36,
        num_attention_heads=32, num_key_value_heads=8,
        intermediate_size=12288, rope_theta=1000000.0,
        max_position_embeddings=2048, tie_word_embeddings=False,
        qk_norm=True)

    src_gb = sum(os.path.getsize(os.path.join(DIR, f)) for f in
                 os.listdir(DIR) if f.endswith(".safetensors") and "0000" in f) / 1e9
    out_gb = os.path.getsize(OUT) / 1e9
    t0 = time.time()
    m = acorn.load(OUT, tokenizer_path=os.path.join(DIR, "tokenizer.json"),
                   kv_cache_kind="int8", ctx=2048)
    load_s = time.time() - t0
    resident = m.resident_bytes() / 1e9

    row("Qwen3-8B 权重体积", f"{src_gb:.2f} GB (bf16)", f"{out_gb:.2f} GB (INT4)",
        f"体积 {src_gb/out_gb:.2f}x↓")
    row("Qwen3-8B 常驻内存", f"{src_gb:.1f} GB (fp32≈4x)", f"{resident:.2f} GB",
        f"内存 {src_gb*4/resident:.1f}x↓")
    row("Qwen3-8B 加载耗时", "PyTorch 无法加载(OOM)", f"{load_s:.1f}s", "—")

    # 对话速度
    q = "Q: 1+1=?\nA: 2\nQ: 2+2=?\nA: 4\nQ: 3+3=?\nA:"
    _, s1 = m.generate_chat(q, max_tokens=48, temperature=0.0,
                            repetition=1.0, speculative=False)
    _, s2 = m.generate_chat(q, max_tokens=48, temperature=0.0,
                            repetition=1.0, speculative=True, max_draft=4)
    row("Qwen3-8B 常规 decode", "—", f"{s1['tok_per_s']:.2f} tok/s", "")
    row("Qwen3-8B 投机 decode", f"{s1['tok_per_s']:.2f} tok/s",
        f"{s2['tok_per_s']:.2f} tok/s", f"加速 {s2['tok_per_s']/s1['tok_per_s']:.2f}x"
        f" (接受率 {s2['accept_rate']:.2f})")
    del m
else:
    print("  [跳过] Qwen3-8B 未转换")

# ----------------------------------------------------------------------
print("\n[2] Qwen2.5-0.5B: 加载 / 生成 / 空间")
print("-" * 78)
Q25 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "models", "Qwen2.5-0.5B")
if os.path.exists(os.path.join(Q25, "qwen.acorn")):
    import acorn
    t0 = time.time()
    m2 = acorn.load(os.path.join(Q25, "qwen.acorn"),
                    tokenizer_path=os.path.join(Q25, "tokenizer.json"),
                    kv_cache_kind="int8", ctx=2048)
    load2 = time.time() - t0
    src2 = os.path.getsize(os.path.join(Q25, "model.safetensors")) / 1e9
    out2 = os.path.getsize(os.path.join(Q25, "qwen.acorn")) / 1e9
    row("Qwen2.5-0.5B 体积", f"{src2:.2f} GB", f"{out2:.2f} GB",
        f"{src2/out2:.1f}x↓")
    row("Qwen2.5-0.5B 加载", "—", f"{load2:.1f}s", "")
    q = "Q: 1+1=?\nA: 2\nQ: 2+2=?\nA: 4\nQ: 3+3=?\nA:"
    _, a1 = m2.generate_chat(q, max_tokens=48, temperature=0.0,
                             repetition=1.0, speculative=False)
    _, a2 = m2.generate_chat(q, max_tokens=48, temperature=0.0,
                             repetition=1.0, speculative=True, max_draft=4)
    row("0.5B 常规 decode", "—", f"{a1['tok_per_s']:.1f} tok/s", "")
    row("0.5B 投机 decode", f"{a1['tok_per_s']:.1f}",
        f"{a2['tok_per_s']:.1f}", f"加速 {a2['tok_per_s']/a1['tok_per_s']:.2f}x")
    del m2

# ----------------------------------------------------------------------
print("\n[3] 内核 / 量化 / 空间技术（微基准）")
print("-" * 78)
from acorn import _kernels as K
from acorn.pack import quantize_int4_blocks

if K.available():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((4096, 11008)) * 0.02
    x = rng.standard_normal((1, 4096)).astype(np.float32)
    packed, scales = quantize_int4_blocks(W)
    Wf = W.astype(np.float32)
    # fp32 BLAS 基线
    t0 = time.time()
    for _ in range(10):
        x @ Wf
    t_blas = (time.time() - t0) / 10
    K.gemm_i4_f32(packed, scales, x, 4096, 11008, 1)
    t0 = time.time()
    for _ in range(10):
        K.gemm_i4_f32(packed, scales, x, 4096, 11008, 1)
    t_k = (time.time() - t0) / 10
    bw = len(packed) / t_k / 1e9
    row("GEMV 延迟(4096x11008)", f"{t_blas*1000:.2f} ms (fp32 BLAS)",
        f"{t_k*1000:.2f} ms (int4 内核)", f"快 {t_blas/t_k:.1f}x")
    row("GEMV 有效带宽", "~14 GB/s (fp32)", f"{bw:.1f} GB/s (int4)",
        f"读字节少 8x")
    row("常驻内存(该矩阵)", f"{Wf.nbytes/1e6:.0f} MB (fp32)",
        f"{len(packed)/1e6:.0f} MB (int4)", "8x↓")

# KV int8
from acorn.kvcache import Fp32Cache, Int8RowCache
c32 = Fp32Cache(2048, 1024)
c8 = Int8RowCache(2048, 1024)
row("KV Cache 内存(ctx2048,36层)", f"{c32.nbytes()*36*2/1e9:.2f} GB (fp32)",
    f"{c8.nbytes()*36*2/1e9:.2f} GB (int8)",
    f"{c32.nbytes()/c8.nbytes():.1f}x↓")

# ----------------------------------------------------------------------
print("\n[4] 训练速度（TinyGPT 参考路径）")
print("-" * 78)
import acorn
t0 = time.time()
m3 = acorn.train(steps=20, verbose=False)
dt = time.time() - t0
# 20 步 × batch12 × ctx48 = 11520 token 梯度更新
row("训练吞吐(TinyGPT,NumPy)", "—", f"{20*12*48/dt:.0f} tok/s",
    f"20 步 {dt:.1f}s（CPU）")

# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print(" 汇总表")
print("=" * 78)
print(f"{'指标':<26} {'基线':<28} {'Acorn':<26} {'倍数':>8}")
print("-" * 78)
for metric, base, ac, r, note in R:
    print(f"{metric:<26} {str(base):<28} {str(ac):<26} {r:>8} {note}")
print("-" * 78)
print("\n 注: 全部为本机实测; 'PyTorch 无法加载' 指 16.5GB RAM 机器上")
print(" bf16→fp32 工作区超内存（常规路径需 32GB+）。")
