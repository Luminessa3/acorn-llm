"""
bench_stream.py — 层流式加载实测（"更小空间"的兑现）
=====================================================
同一份 7B 规格权重，两种加载方式对比:
  A. 全量常驻: 内存 = 模型压缩态大小 (2.91 GB)
  B. 层流式  : 内存 = 少数层 (几十 MB) + 磁盘常驻

实测: 常驻内存、decode 吞吐（流式的磁盘 IO 代价）
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from acorn import llama as llama_mod
from acorn.pack import quantize_int4_blocks, save_acorn_stream

L, d, H, KV, FFN, V = 32, 4096, 32, 8, 11008, 32000
hd = d // H
path = "stream_test.acorn"

specs = [("model.embed_tokens.weight", (d, V), True, True),
         ("model.norm.weight", (d,), False, False)]
for li in range(L):
    pre = f"model.layers.{li}."
    specs += [
        (pre + "input_layernorm.weight", (d,), False, False),
        (pre + "post_attention_layernorm.weight", (d,), False, False),
        (pre + "self_attn.qkv_proj.weight", (d, (H + 2 * KV) * hd), True, False),
        (pre + "self_attn.o_proj.weight", (H * hd, d), True, False),
        (pre + "mlp.gate_up_proj.weight", (d, 2 * FFN), True, False),
        (pre + "mlp.down_proj.weight", (FFN, d), True, False),
    ]
rng = np.random.default_rng(0)


def gen():
    for name, shape, is_int4, _ in specs:
        if not is_int4:
            yield np.ones(shape, dtype="float32").tobytes(), None
            continue
        rows, cols = shape
        W = (rng.standard_normal((rows, cols), dtype=np.float32) * 0.02)
        p, s = quantize_int4_blocks(W)
        yield p, s


hs = []
for name, shape, is_int4, is_emb in specs:
    if is_int4:
        rows, cols = shape
        hs.append({"name": name, "dtype": "int4", "shape": [rows, cols],
                   "scales": [0.0] * cols, "layout": "blocks", "gatherable": is_emb})
    else:
        hs.append({"name": name, "dtype": "fp32", "shape": list(shape), "scales": None})
cfg = llama_mod.LlamaConfig(vocab_size=V, hidden_size=d, num_hidden_layers=L,
                            num_attention_heads=H, num_key_value_heads=KV,
                            intermediate_size=FFN, max_position_embeddings=4096)
print(f"构建 {path} ...")
save_acorn_stream(path, cfg.to_dict(), hs, [], gen())
size = os.path.getsize(path)
print(f"  产物 {size/1e9:.2f} GB")

import acorn

print("\nA. 全量常驻:")
model = acorn.load(path)
print(f"  常驻内存 {model.resident_bytes()/1e9:.2f} GB")
m = model._llama
logits, cache = m.forward([1])          # warmup
t0 = time.time()
for i in range(6):
    logits, cache = m.forward([i + 2], cache=cache)
dt_full = (time.time() - t0) / 6
print(f"  吞吐 ~{1/dt_full:.2f} tok/s")

print("\nB. 层流式 (max_resident_layers=2):")
sm = acorn.runtime.load_streaming(path, max_resident_layers=2)
sm._llama.forward([1])      # warmup
t0 = time.time()
cache = None
for i in range(6):
    logits, cache = sm._llama.forward([i + 2], cache=cache)
dt_stream = (time.time() - t0) / 6
st = sm._llama.store.stats()
print(f"  常驻内存 {st['resident_bytes']/1e6:.1f} MB "
      f"({st['resident_bytes']/1e9:.4f} GB) = 全量的 {st['resident_bytes']/model.resident_bytes():.2%}")
print(f"  吞吐 ~{1/dt_stream:.2f} tok/s (磁盘 IO 代价: 慢 {dt_stream/dt_full:.1f}x)")
print(f"\n空间对比: {model.resident_bytes()/1e9:.2f} GB -> {st['resident_bytes']/1e6:.1f} MB "
      f"= 省 {model.resident_bytes()/max(st['resident_bytes'],1):.0f}x")
sm._llama.store.close()
os.remove(path)
