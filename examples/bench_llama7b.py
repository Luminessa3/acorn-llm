"""
bench_llama7b.py — 真实 LLaMA-7B 规格全流水线实测
==================================================
按 LLaMA-7B 规格（L=32, d=4096, H=32, KV=8, FFN=11008, V=32000）逐层
生成随机权重并**流式**转换为 INT4 .acorn（内存峰值 = 单个张量），实测:

  - 转换耗时与产物体积
  - 常驻内存（压缩态，0.5 B/参数）
  - decode 吞吐（真实 KV Cache 主循环 + 原生内核）

注: 权重为随机数（不训练），测的是"框架在真实规模下的工程指标"。
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from acorn import llama as llama_mod
from acorn.pack import quantize_int4_blocks, save_acorn_stream


def build_specs(L, d, H, KV, FFN, V):
    """列出所有张量：(name, shape, is_int4, gatherable)。"""
    hd = d // H
    specs = [("model.embed_tokens.weight", (d, V), True, True),
             ("model.norm.weight", (d,), False, False)]
    for li in range(L):
        pre = f"model.layers.{li}."
        specs += [
            (pre + "input_layernorm.weight", (d,), False, False),
            (pre + "post_attention_layernorm.weight", (d,), False, False),
            # 融合: q/k/v 一次 GEMM
            (pre + "self_attn.qkv_proj.weight", (d, (H + 2 * KV) * hd), True, False),
            (pre + "self_attn.o_proj.weight", (H * hd, d), True, False),
            # 融合: gate/up 一次 GEMM
            (pre + "mlp.gate_up_proj.weight", (d, 2 * FFN), True, False),
            (pre + "mlp.down_proj.weight", (FFN, d), True, False),
        ]
    return specs


def main():
    out = "llama7b.acorn"
    L, d, H, KV, FFN, V = 32, 4096, 32, 8, 11008, 32000
    hd = d // H
    specs = build_specs(L, d, H, KV, FFN, V)
    n_params = sum((int(np.prod(s)) for _, s, _, _ in specs))

    rng = np.random.default_rng(0)

    def data_iter():
        for name, shape, is_int4, is_emb in specs:
            if not is_int4:
                # RMSNorm 增益: 1D fp32
                yield np.ones(shape, dtype="float32").tobytes(), None
                continue
            rows, cols = shape
            W = (rng.standard_normal((rows, cols), dtype=np.float32) * 0.02)
            packed, scales = quantize_int4_blocks(W)
            yield packed, scales

    cfg = llama_mod.LlamaConfig(vocab_size=V, hidden_size=d, num_hidden_layers=L,
                                num_attention_heads=H, num_key_value_heads=KV,
                                intermediate_size=FFN, max_position_embeddings=4096)

    header_specs = []
    for name, shape, is_int4, is_emb in specs:
        if is_int4:
            rows, cols = shape
            header_specs.append({
                "name": name, "dtype": "int4", "shape": [rows, cols],
                "scales": [0.0] * cols,      # 仅用于 header 计算字节数
                "layout": "blocks", "gatherable": is_emb,
            })
        else:
            header_specs.append({
                "name": name, "dtype": "fp32", "shape": list(shape),
                "scales": None,
            })

    print(f"流式转换 LLaMA-7B 规格权重 -> INT4 .acorn "
          f"(L={L} d={d} H={H} KV={KV} FFN={FFN} V={V})")
    print(f"  参数量 {n_params/1e9:.2f}B | 张量 {len(specs)} 个")
    t0 = time.time()
    save_acorn_stream(out, cfg.to_dict(), header_specs, [], data_iter())
    conv_s = time.time() - t0
    out_bytes = os.path.getsize(out)
    print(f"  转换耗时 {conv_s:.1f}s | 产物 {out_bytes/1e9:.2f} GB "
          f"({n_params*4/out_bytes:.2f}x vs fp32)")

    print("\n加载 + 常驻内存 + decode 吞吐 ...")
    import acorn
    t0 = time.time()
    model = acorn.load(out)
    load_s = time.time() - t0
    resident = model.resident_bytes()
    print(f"  加载 {load_s:.1f}s | 常驻 {resident/1e9:.2f} GB "
          f"(= fp32 的 {resident/(n_params*4):.1%})")

    n = 8
    t0 = time.time()
    ids = model.generate("", max_tokens=n, temperature=0.8, top_k=40, seed=1)
    dt = time.time() - t0
    print(f"  decode {n} tokens: {dt:.2f}s -> {n/dt:.2f} tok/s "
          f"(有效带宽 {resident/dt/1e9:.2f} GB/s)")

    os.remove(out)
    print(f"\n目标 (RUNTIME_PLAN §9): 7B INT4 @ 8GB 笔记本 >= 5 tok/s")
    print(f"实测: {resident/1e9:.2f} GB 常驻, {n/dt:.2f} tok/s")


if __name__ == "__main__":
    main()
