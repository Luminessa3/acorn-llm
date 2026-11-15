"""
bench_large.py — 大模型规模模拟：内存占用 + decode 吞吐
=======================================================
用真实 LLaMA 规格（L=32, d=4096, H=32, KV=8, FFN=11008）构造随机权重的
INT4 模型，实测:
  - 压缩态常驻内存 (GB)
  - decode 吞吐 (tok/s)
  - 与 fp32 物化方案的对比

这是 RUNTIME_PLAN §9 "7B INT4 @ 8GB, >=5 tok/s" 目标的直接验证路径:
  同样的权重规格，用我们的 int4 内核跑，测真实数字。
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

import numpy as np

from acorn import _kernels as K
from acorn.pack import quantize_int4_blocks


def build_llama_like(L=32, d=4096, H=32, KV=8, FFN=11008, V=32000, seed=0):
    """构造 LLaMA 规格的权重矩阵（int4 blocks 布局），返回 (tensors, meta)。"""
    rng = np.random.default_rng(seed)
    hd = d // H
    tensors = {}

    def q(rows, cols, scale=0.02):
        W = (rng.standard_normal((rows, cols)) * scale).astype("float64")
        packed, scales = quantize_int4_blocks(W)
        return packed, scales

    for l in range(L):
        tensors[f"wq_{l}"] = q(d, H * hd)
        tensors[f"wk_{l}"] = q(d, KV * hd)
        tensors[f"wv_{l}"] = q(d, H * hd)
        tensors[f"wo_{l}"] = q(H * hd, d)
        tensors[f"w1_{l}"] = q(d, FFN)
        tensors[f"w2_{l}"] = q(FFN, d)
    return tensors, {"L": L, "d": d, "H": H, "KV": KV, "FFN": FFN, "V": V, "hd": hd}


def main():
    spec = {"L": 32, "d": 4096, "H": 32, "KV": 8, "FFN": 11008, "V": 32000}
    print(f"构建 LLaMA-7B 规格权重 (L={spec['L']} d={spec['d']} FFN={spec['FFN']}) ...")
    t0 = time.time()
    tensors, spec = build_llama_like(**spec)
    build_s = time.time() - t0

    n_params = 0
    int4_bytes = 0
    for (packed, scales), name in zip(tensors.values(), tensors.keys()):
        cols = len(scales)
        rows = len(packed) * 2 // cols
        n_params += rows * cols
        int4_bytes += len(packed) + 4 * len(scales)

    print(f"  构建耗时 {build_s:.1f}s")
    print(f"  矩阵参数量 : {n_params/1e9:.2f} B")
    print(f"  int4 常驻  : {int4_bytes/1e9:.2f} GB  (fp32 等价 {n_params*4/1e9:.2f} GB)")
    print(f"  压缩比     : {n_params*4/int4_bytes:.2f}x")

    # decode 模拟: 每层 6 个矩阵的 GEMV
    print(f"\ndecode 模拟 (每 token 需读全部权重一遍):")
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, spec["d"])).astype(np.float32)
    xkv = rng.standard_normal((1, spec["KV"] * spec["hd"])).astype(np.float32)
    xff = rng.standard_normal((1, spec["FFN"])).astype(np.float32)

    for nthreads in (1, 4, 8, 16):
        # 预热
        for l in range(spec["L"]):
            for key, xv in (("wq", x), ("wk", xkv), ("wv", x), ("wo", x),
                            ("w1", x), ("w2", xff)):
                packed, scales = tensors[f"{key}_{l}"]
                rows = len(packed) * 2 // len(scales)
                K.gemm_i4_f32(packed, scales, xv, rows, len(scales), 1, nthreads=nthreads)
        t0 = time.time()
        for l in range(spec["L"]):
            for key, xv in (("wq", x), ("wk", xkv), ("wv", x), ("wo", x),
                            ("w1", x), ("w2", xff)):
                packed, scales = tensors[f"{key}_{l}"]
                rows = len(packed) * 2 // len(scales)
                K.gemm_i4_f32(packed, scales, xv, rows, len(scales), 1, nthreads=nthreads)
        dt = time.time() - t0
        bw = int4_bytes / dt / 1e9
        print(f"  threads={nthreads:2d}: {dt*1000:8.1f} ms/token  -> {1/dt:6.2f} tok/s"
              f"   (有效带宽 {bw:5.2f} GB/s)")

    print(f"\n对比目标(RUNTIME_PLAN §9): 7B INT4 @ DDR4 笔记本 >= 5 tok/s")


if __name__ == "__main__":
    main()
