"""
test_v32.py — 真实模型 LoRA 微调(训推一体)回归
===============================================
1. **可微前向 == 引擎数值前向**(手写可微实现 vs 引擎实现, 必须一致)
2. LoRA 注入后前向与基座一致(B=0 初始化)
3. 反向传播给适配器产生非零梯度(基座冻结)
4. 训练若干步后 loss 下降
5. merge + 重量化写盘 -> .acorn 可加载且前向一致(int4 误差内)
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import acorn  # noqa: E402
import importlib
from acorn.llama import LlamaConfig, LlamaModel  # noqa: E402

LM = importlib.import_module("acorn.llama")
LT = importlib.import_module("acorn.llama_train")
PK = importlib.import_module("acorn.pack")
AG = importlib.import_module("acorn._autograd")

PASS = 0

V, D, L, INTER, H, KVH = 97, 32, 2, 64, 4, 2
HEAD = 8


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def build_int4_model(seed=0):
    """造一个 2 层小模型(int4 压缩态, 与真实容器同构)。"""
    rng = np.random.default_rng(seed)
    cfg = LlamaConfig(vocab_size=V, hidden_size=D, num_hidden_layers=L,
                      num_attention_heads=H, num_key_value_heads=KVH,
                      intermediate_size=INTER, max_position_embeddings=64,
                      tie_word_embeddings=True)
    fp = {"model.embed_tokens.weight": (rng.standard_normal((D, V)) * 0.3).astype("float32"),
          "model.norm.weight": np.ones(D, dtype="float32")}
    for li in range(L):
        pre = f"model.layers.{li}."
        fp[pre + "input_layernorm.weight"] = np.ones(D, dtype="float32")
        fp[pre + "post_attention_layernorm.weight"] = np.ones(D, dtype="float32")
        fp[pre + "self_attn.qkv_proj.weight"] = (
            rng.standard_normal((D, H * HEAD + 2 * KVH * HEAD)) * 0.2).astype("float32")
        fp[pre + "self_attn.o_proj.weight"] = (
            rng.standard_normal((H * HEAD, D)) * 0.2).astype("float32")
        fp[pre + "mlp.gate_up_proj.weight"] = (
            rng.standard_normal((D, 2 * INTER)) * 0.2).astype("float32")
        fp[pre + "mlp.down_proj.weight"] = (
            rng.standard_normal((INTER, D)) * 0.2).astype("float32")
    # 量化成 int4(与真实容器同构)
    tensors = {}
    for name, arr in fp.items():
        if arr.ndim == 2:
            packed, scales = PK.quantize_int4_blocks(arr, group=0)
            tensors[name] = PK.Int4Tensor(packed, scales, arr.shape[0], arr.shape[1],
                                        gatherable=name.endswith("embed_tokens.weight"))
        else:
            tensors[name] = arr
    return cfg, tensors


def test_forward_matches_numeric():
    """可微前向 == 引擎数值前向(这是整个训练路径的地基)。

    注意: 引擎 forward() 只返回【最后一个位置】的 logits (V,),
    而可微前向返回全序列 (n, V) -> 必须按同一口径比较, 否则会广播成错比。
    """
    cfg, tensors = build_int4_model()
    ids = [1, 5, 9, 13, 2, 40, 33, 21]
    numeric = LM.LlamaModel(cfg, tensors, layout="acorn", kv_cache_kind="fp32",
                            ctx=64)
    lg_last, _ = numeric.forward(list(ids))          # (V,) 末位置
    trainer = LT.LlamaLoRA(cfg.to_dict(), tensors, rank=4, alpha=8.0)
    lg_ag = np.asarray(trainer.forward(ids).data, dtype="float64")   # (n, V)
    lv_last = np.asarray(lg_last, dtype="float64")
    rel = float(np.abs(lg_ag[-1] - lv_last).max() / (np.abs(lv_last).max() + 1e-9))
    ok("可微前向(末位置) == 引擎前向", rel < 1e-4, f"rel={rel:.2e}")
    # 全序列逐位置对照(引擎内部 _forward_collect 返回 (n,V))
    all_num = np.asarray(numeric._forward_collect(list(ids), None), dtype="float64")
    rel2 = float(np.abs(lg_ag - all_num).max() / (np.abs(all_num).max() + 1e-9))
    ok("可微前向(全序列) == 引擎前向", rel2 < 1e-4, f"rel={rel2:.2e}")


def test_lora_zero_init_keeps_forward():
    cfg, tensors = build_int4_model()
    ids = [1, 5, 9, 13]
    trainer = LT.LlamaLoRA(cfg.to_dict(), tensors, rank=4, alpha=8.0)
    lg = np.asarray(trainer.forward(ids).data, dtype="float64")
    base = LM.LlamaModel(cfg, tensors, layout="acorn", kv_cache_kind="fp32",
                         ctx=64)
    lg0, _ = base.forward(list(ids))       # (V,) 末位置
    lg0 = np.asarray(lg0, dtype="float64")
    rel = float(np.abs(lg[-1] - lg0).max() / (np.abs(lg0).max() + 1e-9))
    ok("LoRA 零初始化前向不变", rel < 1e-5, f"rel={rel:.2e}")


def test_gradients_flow():
    cfg, tensors = build_int4_model()
    trainer = LT.LlamaLoRA(cfg.to_dict(), tensors, rank=4, alpha=8.0)
    ids = [1, 5, 9, 13, 2, 40]
    node = trainer.loss(ids, [5, 9, 13, 2, 40, 33])
    AG.backward(node)
    grads = []
    for A, B in trainer.adapters.values():
        grads += [A.grad, B.grad]
    assert grads
    nz = sum(1 for g in grads if g is not None
             and float(np.abs(np.asarray(g)).max()) > 0)
    ok("适配器收到非零梯度", nz > 0, f"({nz}/{len(grads)} 个张量有梯度)")
    # LoRA 标准行为: B=0 初始化 -> 第一步 dL/dA=0、dL/dB≠0;
    # 更新一步后 A 必须也拿到梯度(否则说明反向图断了)
    from acorn.train import AdamW
    opt = AdamW(trainer.parameters(), lr=0.05)
    opt.step()
    node2 = trainer.loss(ids, [5, 9, 13, 2, 40, 33])
    AG.backward(node2)
    a_nz = sum(1 for A, B in trainer.adapters.values()
               if A.grad is not None
               and float(np.abs(np.asarray(A.grad)).max()) > 0)
    ok("更新后 A 矩阵也收到梯度", a_nz == len(trainer.adapters),
       f"({a_nz}/{len(trainer.adapters)})")


def test_training_reduces_loss():
    cfg, tensors = build_int4_model()
    trainer = LT.LlamaLoRA(cfg.to_dict(), tensors, rank=4, alpha=8.0)
    ids = [1, 5, 9, 13, 2, 40, 33, 21, 7, 11]
    tgt, xin = ids[1:], ids[:-1]
    from acorn.train import AdamW
    opt = AdamW(trainer.parameters(), lr=0.05)
    losses = []
    for _ in range(6):
        node = trainer.loss(xin, tgt)
        losses.append(float(node.data))
        AG.backward(node)
        opt.step()
    ok("训练降 loss", losses[-1] < losses[0],
       f"{losses[0]:.4f} -> {losses[-1]:.4f}")


def test_group_preserved_on_requantize():
    """重新量化必须沿用基座的 int4 分组(否则质量悄悄下降)。"""
    cfg, tensors = build_int4_model()
    # 把某个张量改成 g=4 分组(模拟"基座是分组量化")
    name = "model.layers.0.self_attn.qkv_proj.weight"
    arr = np.asarray(tensors[name].dequantize(), dtype="float32")
    packed, scales = PK.quantize_int4_blocks(arr, group=4)
    tensors[name] = PK.Int4Tensor(packed, scales, arr.shape[0], arr.shape[1],
                                 gatherable=False, group=4)
    trainer = LT.LlamaLoRA(cfg.to_dict(), tensors, rank=4, alpha=8.0)
    ok("训练器记录了基座分组", trainer.groups.get(name) == 4,
       f"group={trainer.groups.get(name)}")
    merged = trainer.merge()
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "tuned.acorn")
    LT.save_tuned(path, merged, trainer.groups, cfg.to_dict(), [])
    cfg2, t2, _ = PK.load_acorn(path)
    g2 = getattr(t2[name], "group", None)
    ok("写盘后分组保持不变", g2 == 4, f"group={g2}")
    # 嵌入表仍可 gather(否则加载后不能生成)
    emb = t2["model.embed_tokens.weight"]
    ok("嵌入表可 gather", bool(getattr(emb, "gatherable", False)))
    os.remove(path)


def test_merge_and_requantize():
    cfg, tensors = build_int4_model()
    trainer = LT.LlamaLoRA(cfg.to_dict(), tensors, rank=4, alpha=8.0)
    merged = trainer.merge()
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "tuned.acorn")
    specs = []
    for name, arr in merged.items():
        arr = np.asarray(arr, dtype="float32")
        if arr.ndim == 2:
            packed, scales = PK.quantize_int4_blocks(arr, group=0)
            specs.append({"name": name, "dtype": "int4",
                          "shape": [arr.shape[0], arr.shape[1]],
                          "data": packed, "scales": scales, "layout": "blocks",
                          "gatherable": name.endswith("embed_tokens.weight")})
        else:
            specs.append({"name": name, "dtype": "fp32", "shape": list(arr.shape),
                          "data": arr.tobytes(), "scales": None})
    PK.save_acorn(path, cfg.to_dict(), specs, [])
    cfg2, t2, _ = PK.load_acorn(path)
    ids = [1, 5, 9, 13]
    m2 = LM.LlamaModel(LM.LlamaConfig.from_dict(cfg2), t2, layout="acorn",
                       kv_cache_kind="fp32", ctx=64)
    lg2, _ = m2.forward(list(ids))
    ref = LM.LlamaModel(cfg, tensors, layout="acorn", kv_cache_kind="fp32",
                        ctx=64)
    lg1, _ = ref.forward(list(ids))
    rel = float(np.abs(np.asarray(lg2) - np.asarray(lg1)).max()
                / (np.abs(np.asarray(lg1)).max() + 1e-9))
    ok("写回的 .acorn 可加载且前向一致", rel < 0.2, f"rel={rel:.2e} (int4 误差内)")
    os.remove(path)


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.32 真实模型 LoRA(训推一体)回归")
    test_forward_matches_numeric()
    test_lora_zero_init_keeps_forward()
    test_gradients_flow()
    test_training_reduces_loss()
    test_group_preserved_on_requantize()
    test_merge_and_requantize()
    print(f"\n全部通过 ({PASS} 项)")
