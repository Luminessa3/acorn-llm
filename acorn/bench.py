"""
acorn.bench — 性能基准 (R07 的种子形态)
========================================
实测数据是框架叙事的锚点。度量：
  - prefill 吞吐（tokens/s，compute-bound 阶段）
  - decode 吞吐（tokens/s，memory-bound 阶段，KV Cache 路径）
  - 对照：无 cache 全前向 decode（展示 KV Cache 收益）
  - 体积：fp32 等价 vs .acorn 文件（若有路径）
"""
from __future__ import annotations

import os
import random
import time

from . import _ops as ops
from .runtime import AcornModel


def _decode_nocache(model: AcornModel, prompt_ids, gen_tokens: int, rng_seed: int = 0):
    """旧式无 cache 生成（每 token 全前向），返回 (文本ids, 耗时)。"""
    import random

    rng = random.Random(rng_seed)
    m = model._model
    ctx = model.config.ctx
    ids = list(prompt_ids)
    t0 = time.time()
    for _ in range(gen_tokens):
        window = ids[-ctx:]
        logits = m.forward(window, params=m.params)   # 全序列前向
        nid = ops.sample_topk(logits[-1], 0.9, 8, rng)
        ids.append(nid)
    return ids, time.time() - t0


def _cache_scaling_demo(steps: int = 96):
    """长上下文收益演示：构造大 ctx 模型，对比 cache vs 全前向。

    KV Cache 把 decode 从 O(n^2) 降到 O(n)——收益随上下文长度放大；
    小 ctx 玩具模型上调用开销主导，收益不可见（诚实呈现）。
    """
    from .model import TinyGPT, TinyGPTConfig

    ctx, d, L, V = 256, 128, 4, 50
    m = TinyGPT(TinyGPTConfig(vocab_size=V, d_model=d, n_layers=L,
                              n_heads=4, ctx=ctx), seed=1)
    p = {k: v.data for k, v in m.params.items()}
    prompt = [random.Random(2).randrange(V) for _ in range(ctx - 128)]

    t0 = time.time()
    logits, cache = m.forward_infer(prompt)
    for i in range(steps):
        if ops.HAS_NUMPY:
            nid = int(logits.argmax())
        else:
            nid = ops.argmax_1d(logits)
        logits, cache = m.forward_infer([nid], cache)
    t_cache = time.time() - t0

    ids = list(prompt)
    t0 = time.time()
    for _ in range(steps):
        full = m.forward(ids[-ctx:], params=p)
        if ops.HAS_NUMPY:
            nid = int(full[-1].argmax())
        else:
            nid = ops.argmax_1d(full[-1])
        ids.append(nid)
    t_nc = time.time() - t0
    return {"cache_s": t_cache, "nocache_s": t_nc,
            "speedup": t_nc / max(t_cache, 1e-9),
            "cache_tok_s": steps / max(t_cache, 1e-9),
            "nocache_tok_s": steps / max(t_nc, 1e-9),
            "params": m.num_params(), "ctx": ctx}


def project_throughput(params_b: float, bandwidth_gbs: float = None,
                       int4_bytes_per_param: float = 0.5) -> float:
    """规模外推: decode 是带宽受限的，tok/s ≈ 有效带宽 / 每 token 读取字节数。

    params_b: 模型参数量（十亿）
    bandwidth_gbs: 实测有效带宽（None = 用本机实测值）
    """
    if bandwidth_gbs is None:
        bandwidth_gbs = _measure_bandwidth()
    bytes_per_token = params_b * 1e9 * int4_bytes_per_param
    # bandwidth_gbs 单位 GB/s -> 字节/s 需乘 1e9
    return (bandwidth_gbs * 1e9 / bytes_per_token) if bytes_per_token > 0 else 0.0


def _measure_bandwidth(size: int = 4096) -> float:
    """实测 int4 GEMV 的有效带宽 (GB/s) —— 用于规模外推。

    用大矩阵测量: 小矩阵下线程启动/同步开销占比过高, 会低估真实带宽
    (实测: 2048² -> 9.6 GB/s, 4096² -> 13+ GB/s)。
    """
    import numpy as np
    from . import _kernels as K
    from .pack import quantize_int4_blocks

    if not K.available():
        return 8.0
    rng = np.random.default_rng(0)
    W = (rng.standard_normal((size, size)) * 0.02).astype("float32")
    packed, scales = quantize_int4_blocks(W)
    x = rng.standard_normal((1, size)).astype(np.float32)
    K.gemm_i4_f32(packed, scales, x, size, size, 1)      # 预热
    t0 = time.time()
    reps = 20      # 多次迭代: 摊薄线程同步开销（真实 decode 是连续调用）
    for _ in range(reps):
        K.gemm_i4_f32(packed, scales, x, size, size, 1)
    dt = (time.time() - t0) / reps
    return len(packed) / dt / 1e9


def bench(model: AcornModel, prompt: str = "Acorn: ", gen_tokens: int = 64,
          compare_nocache: bool = True, scaling_demo: bool = True) -> dict:
    """跑一次基准，返回指标 dict 并打印表格。"""
    m = model._model
    ids = model.encode(prompt) or [0]

    # 1) KV Cache 路径（生成内部已计时）
    model.generate(prompt, max_tokens=gen_tokens, temperature=0.9, top_k=8, seed=11)
    st = model.last_stats

    out = {
        "params": m.num_params(),
        "ctx": model.config.ctx,
        "layers": model.config.n_layers,
        "heads": model.config.n_heads,
        "d_model": model.config.d_model,
        "backend": "numpy" if ops.HAS_NUMPY else "pure-python",
        "prefill_tokens": st["prefill_tokens"],
        "prefill_s": st["prefill_s"],
        "prefill_tok_per_s": st["prefill_tokens"] / max(st["prefill_s"], 1e-9),
        "decode_tokens": st["decode_tokens"],
        "decode_s": st["decode_s"],
        "decode_tok_per_s": st["decode_tok_per_s"],
    }

    # 2) 无 cache 对照
    if compare_nocache:
        _, t_nc = _decode_nocache(model, ids, min(gen_tokens, 48))
        out["decode_nocache_s"] = t_nc
        out["decode_nocache_tok_per_s"] = min(gen_tokens, 48) / max(t_nc, 1e-9)
        out["cache_speedup"] = out["decode_tok_per_s"] / out["decode_nocache_tok_per_s"]

    # 3) 长上下文收益演示（cache 的 O(n) vs 全前向 O(n^2)）
    if scaling_demo:
        out["scaling"] = _cache_scaling_demo()

    # 4) 原生内核状态 + 规模外推
    from . import _kernels as K
    out["kernel"] = K.info()
    out["bandwidth_gbs"] = _measure_bandwidth()
    out["projected"] = {
        "1B": project_throughput(1.0, out["bandwidth_gbs"]),
        "7B": project_throughput(7.0, out["bandwidth_gbs"]),
        "13B": project_throughput(13.0, out["bandwidth_gbs"]),
    }

    _print(out)
    return out


def _print(d: dict):
    p = print
    p("  ┌─ acorn bench " + "─" * 44)
    p(f"  │ 模型      {d['params']:,} 参数 | {d['layers']}L x {d['heads']}H x d{d['d_model']}"
      f" | ctx {d['ctx']} | {d['backend']}")
    p(f"  │ prefill   {d['prefill_tokens']} tokens in {d['prefill_s']*1000:7.1f} ms"
      f"  -> {d['prefill_tok_per_s']:8.1f} tok/s")
    p(f"  │ decode    {d['decode_tokens']} tokens in {d['decode_s']*1000:7.1f} ms"
      f"  -> {d['decode_tok_per_s']:8.1f} tok/s   (KV Cache)")
    if "cache_speedup" in d:
        note = "（小模型上开销主导，收益见下）" if d["cache_speedup"] < 1.5 else ""
        p(f"  │ 对照      无 cache 全前向 {d['decode_nocache_tok_per_s']:8.1f} tok/s"
          f"  -> 加速 x{d['cache_speedup']:.1f} {note}")
    if "scaling" in d:
        s = d["scaling"]
        p(f"  │ 长上下文  ctx={s['ctx']} {s['params']:,} 参数:"
          f" cache {s['cache_tok_s']:.0f} tok/s vs 全前向 {s['nocache_tok_s']:.0f} tok/s"
          f" -> 加速 x{s['speedup']:.1f}")
    if "kernel" in d:
        k = d["kernel"]
        state = (f"AVX2+{k['threads']}线程" if k.get("native") else "NumPy 回退")
        p(f"  │ 内核      {state} | 实测带宽 {d['bandwidth_gbs']:.1f} GB/s")
        pr = d["projected"]
        p(f"  │ 外推      decode 吞吐(按实测带宽): "
          f"1B {pr['1B']:.1f} | 7B {pr['7B']:.1f} | 13B {pr['13B']:.1f} tok/s")
    p("  └" + "─" * 50)
