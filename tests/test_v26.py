"""
test_v26.py — acorn shrink（"越小越好"）回归
=============================================
1. 块级 FFN 剪枝: int4 压缩态裁剪 == fp32 参考剪枝(置零被剪通道), logits 一致
2. shrink(): 剪枝后 config 的 ffn_dim 正确(曾把 in_dim//2 当中间维, 10% 实剪 92%)
3. 丢层: 层重编号正确, 前向 == 跳过该层的参考模型
4. perplexity: 确定性、有限、>= 1
5. CALIB_CORPUS: 句子互不重复(防"抄写"导致困惑度假性暴跌)
6. plan_shrink: 目标可达返回方案, 不可达返回 None
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import acorn  # noqa: E402
from acorn import shrink as SH  # noqa: E402
from acorn.llama import LlamaConfig, LlamaModel  # noqa: E402
from acorn.pack import Int4Tensor, quantize_int4_blocks  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


# ---------- 合成小模型: vocab=64 d=32 4层 inter=64, int4 压缩态 ----------
V, D, L, INTER = 64, 32, 4, 64


def _build(seed=7):
    rng = np.random.default_rng(seed)
    cfg = LlamaConfig(vocab_size=V, hidden_size=D, num_hidden_layers=L,
                      num_attention_heads=2, num_key_value_heads=1,
                      intermediate_size=INTER, max_position_embeddings=128,
                      tie_word_embeddings=False)
    fp = {"model.embed_tokens.weight": (rng.standard_normal((V, D)) * 0.3).astype("float32"),
          "model.norm.weight": np.ones(D, dtype="float32"),
          "lm_head.weight": (rng.standard_normal((D, V)) * 0.3).astype("float32")}
    q = {}
    for li in range(L):
        pre = f"model.layers.{li}."
        fp[pre + "input_layernorm.weight"] = np.ones(D, dtype="float32")
        fp[pre + "post_attention_layernorm.weight"] = np.ones(D, dtype="float32")
        # fp32 参考布局: 线性层 (in, out) —— 与 acorn layout 一致
        fp[pre + "self_attn.qkv_proj.weight"] = (rng.standard_normal((D, 64)) * 0.2).astype("float32")
        # Qwen 系融合 QKV 偏置 —— 校准前向曾因漏加它而全错
        fp[pre + "self_attn.qkv_proj.bias"] = (rng.standard_normal(64) * 0.05).astype("float32")
        fp[pre + "self_attn.o_proj.weight"] = (rng.standard_normal((D, D)) * 0.2).astype("float32")
        fp[pre + "mlp.gate_up_proj.weight"] = (rng.standard_normal((D, 2 * INTER)) * 0.2).astype("float32")
        fp[pre + "mlp.down_proj.weight"] = (rng.standard_normal((INTER, D)) * 0.2).astype("float32")
        for nm in ("self_attn.qkv_proj.weight", "self_attn.o_proj.weight",
                   "mlp.gate_up_proj.weight", "mlp.down_proj.weight"):
            m = fp[pre + nm]
            r, c = m.shape
            pk, sc = quantize_int4_blocks(m)
            q[pre + nm] = Int4Tensor(pk, sc, r, c)
    return cfg, fp, q


def _model(cfg, params):
    return LlamaModel(cfg, params, layout="acorn", kv_cache_kind="fp32", ctx=128)


def _full(fp, q):
    """完整张量字典: fp32 非线性参数 + int4 线性层(与真实容器一致)。"""
    out = dict(fp)
    out.update(q)
    return out


def _cfg_dict():
    return dict(vocab_size=V, hidden_size=D, n_layers=L, n_heads=2,
                n_kv_heads=1, ffn_dim=INTER, max_position_embeddings=128,
                tie_word_embeddings=False)


def test_prune_matches_reference():
    cfg, fp, q = _build()
    ids = [1, 5, 9, 13, 2, 40]
    m_ref = _model(cfg, fp)
    lg_ref_full, _ = m_ref.forward(list(ids))

    # 剪 25%: 用 _ffn_scores 选通道(与 shrink 主流程同序)
    full_q = _full(fp, q)
    new_q = dict(full_q)
    keep_all = {}
    for li in range(L):
        pre = f"model.layers.{li}."
        gu, dw = q[pre + "mlp.gate_up_proj.weight"], q[pre + "mlp.down_proj.weight"]
        scores = SH._ffn_scores(gu, dw)
        inter = gu.out_dim // 2                       # 中间维 = out_dim/2
        k = int(inter * 0.75)
        keep = sorted(np.argsort(scores)[::-1][:k].tolist())
        keep_all[li] = keep
        ngu, ndw = SH._ffn_prune_layer(gu, dw, keep)
        new_q[pre + "mlp.gate_up_proj.weight"] = ngu
        new_q[pre + "mlp.down_proj.weight"] = ndw

    # 剪后 config: 中间维必须同步缩小
    cfg2 = LlamaConfig(vocab_size=V, hidden_size=D, num_hidden_layers=L,
                       num_attention_heads=2, num_key_value_heads=1,
                       intermediate_size=int(INTER * 0.75),
                       max_position_embeddings=128, tie_word_embeddings=False)
    m_pruned = _model(cfg2, new_q)
    lg_p, _ = m_pruned.forward(list(ids))

    # fp32 参考: 从**解量化的 int4 权重**出发(排除量化误差, 只对拍剪枝本身),
    # 被剪通道置零(行列), 中间维不变 —— 数学上等价于剪掉
    ref = {}
    for k, v in fp.items():
        ref[k] = v
    for k, v in q.items():
        ref[k] = np.asarray(v.dequantize(), dtype="float32")
    for li in range(L):
        pre = f"model.layers.{li}."
        keep = keep_all[li]
        drop_g = [j for j in range(INTER) if j not in set(keep)]
        gu = ref[pre + "mlp.gate_up_proj.weight"].copy()
        gu[:, drop_g] = 0.0                                   # gate 列
        gu[:, [INTER + j for j in drop_g]] = 0.0              # up 列
        ref[pre + "mlp.gate_up_proj.weight"] = gu
        dw = ref[pre + "mlp.down_proj.weight"].copy()
        dw[drop_g, :] = 0.0                                   # down 行
        ref[pre + "mlp.down_proj.weight"] = dw
    m_masked = _model(cfg, ref)
    lg_m, _ = m_masked.forward(list(ids))

    rel = float(np.abs(np.asarray(lg_p) - np.asarray(lg_m)).max()
                / (np.abs(np.asarray(lg_m)).max() + 1e-12))
    ok("块级 FFN 剪枝 == fp32 置零参考 (logits)", rel < 1e-4, f"rel={rel:.2e}")

    # 剪枝真的会改变输出(且不是灾难): 与全模型 logits 有差异但有限
    d_full = float(np.abs(np.asarray(lg_p) - np.asarray(lg_ref_full)).max())
    ok("剪枝 25% 输出有变化且有限", 1e-3 < d_full < 1e9, f"maxΔ={d_full:.3f}")


def test_shrink_config_and_bytes():
    _, fp, q = _build()
    new_q, new_cfg, rep = SH.shrink(_full(fp, q), _cfg_dict(), prune_ffn=0.25,
                                    drop_layers=(), verbose=False)
    ok("shrink 更新 ffn_dim", new_cfg["ffn_dim"] == int(INTER * 0.75),
       f"ffn_dim={new_cfg['ffn_dim']} (期望 {int(INTER*0.75)})")
    ok("shrink 报告体积下降", 0 < rep["bytes_after"] < rep["bytes_before"],
       f"{rep['bytes_before']} -> {rep['bytes_after']} B")

    gu = new_q["model.layers.0.mlp.gate_up_proj.weight"]
    ok("剪后 gate_up out_dim 正确", gu.out_dim == 2 * int(INTER * 0.75),
       f"out_dim={gu.out_dim}")
    dw = new_q["model.layers.0.mlp.down_proj.weight"]
    ok("剪后 down in_dim 正确", dw.in_dim == int(INTER * 0.75),
       f"in_dim={dw.in_dim}")


def test_drop_layers():
    cfg, fp, q = _build()
    ids = [3, 7, 11, 19]
    new_q, new_cfg, rep = SH.shrink(_full(fp, q), _cfg_dict(), prune_ffn=0.0,
                                    drop_layers=[1], verbose=False)
    ok("丢层后 n_layers 减 1", new_cfg["n_layers"] == L - 1,
       f"n_layers={new_cfg['n_layers']}")
    ok("丢层后无残留层名", "model.layers.1." not in {n[:16] for n in new_q},
       "层 1 已移除并重编号")

    # 参考: 去掉第 1 层(重编号); 线性层用解量化 int4 权重(排除量化误差)
    base = dict(fp)
    for k, v in q.items():
        base[k] = np.asarray(v.dequantize(), dtype="float32")
    ref = {}
    for k, v in base.items():
        if k.startswith("model.layers.1."):
            continue
        if k.startswith("model.layers."):
            li = int(k.split(".")[2])
            if li > 1:
                k = f"model.layers.{li - 1}." + k.split(".", 3)[3]
        ref[k] = v
    cfg_ref = LlamaConfig(vocab_size=V, hidden_size=D, num_hidden_layers=L - 1,
                          num_attention_heads=2, num_key_value_heads=1,
                          intermediate_size=INTER, max_position_embeddings=128,
                          tie_word_embeddings=False)
    m_a = _model(cfg_ref, new_q)
    m_b = _model(cfg_ref, ref)
    la, _ = m_a.forward(list(ids))
    lb, _ = m_b.forward(list(ids))
    rel = float(np.abs(np.asarray(la) - np.asarray(lb)).max()
                / (np.abs(np.asarray(lb)).max() + 1e-12))
    ok("丢层前向 == 参考模型(跳过该层)", rel < 1e-5, f"rel={rel:.2e}")


def test_perplexity_and_corpus():
    cfg, fp, _ = _build()
    m = _model(cfg, fp)
    text_ids = [1, 5, 9, 13, 2, 40, 33, 21]

    class _Tok:
        def encode(self, t, allow_special=True):
            return text_ids

    p1 = SH.perplexity(m, "x", tok=_Tok())
    p2 = SH.perplexity(m, "x", tok=_Tok())
    ok("perplexity 确定性", p1 == p2, f"ppl={p1:.3f}")
    ok("perplexity 有限且 >= 1", bool(np.isfinite(p1)) and p1 >= 1.0,
       f"ppl={p1:.3f}")

    sents = [s for s in SH.CALIB_CORPUS.replace("。", "。\n").splitlines() if s]
    ok("CALIB_CORPUS 句子互不重复", len(sents) == len(set(sents)),
       f"{len(sents)} 句, 去重后 {len(set(sents))}")


def test_probe_forward_matches_engine():
    """校准前向必须与引擎逐位一致(含 QKV 偏置路径)。"""
    cfg, fp, q = _build()
    m = _model(cfg, _full(fp, q))
    ids = [1, 5, 9, 13, 2, 40, 33]
    lg_engine, _ = m.forward(list(ids))
    out = SH._probe_forward(m, [ids], want_logits=True)
    rel = float(np.abs(np.asarray(out["logits"]) - np.asarray(lg_engine)).max()
                / (np.abs(np.asarray(lg_engine)).max() + 1e-12))
    ok("校准前向 logits == 引擎", rel < 1e-4, f"rel={rel:.2e}")

    red = SH.layer_redundancy(m, ids)
    ok("layer_redundancy 返回全部层", [r["layer"] for r in red] == list(range(L)))


def test_act_aware_scores():
    cfg, fp, q = _build()
    m = _model(cfg, _full(fp, q))
    ids_list = [[1, 5, 9, 13, 2, 40], [3, 7, 11, 19, 33, 21, 8, 50]]

    act = SH.ffn_act_scores(m, ids_list)
    ok("ffn_act_scores 覆盖全部层", sorted(act) == list(range(L)))
    ok("ffn_act_scores 每层长度 = 中间维",
       all(len(v) == INTER for v in act.values()))
    ok("ffn_act_scores 非负有限",
       all(bool(np.all(np.isfinite(v))) and bool(np.all(v >= 0))
           for v in act.values()))

    # 确定性
    act2 = SH.ffn_act_scores(m, ids_list)
    ok("ffn_act_scores 确定性",
       all(np.array_equal(act[k], act2[k]) for k in act))

    # 用激活分数走 shrink: 块级剪枝仍必须 == 同一 keep 集的置零参考
    ids = [1, 5, 9, 13, 2, 40]
    new_q, new_cfg, _ = SH.shrink(_full(fp, q), _cfg_dict(), prune_ffn=0.25,
                                  verbose=False, act_scores=act)
    cfg2 = LlamaConfig(vocab_size=V, hidden_size=D, num_hidden_layers=L,
                       num_attention_heads=2, num_key_value_heads=1,
                       intermediate_size=int(INTER * 0.75),
                       max_position_embeddings=128, tie_word_embeddings=False)
    m_pruned = _model(cfg2, new_q)
    lg_p, _ = m_pruned.forward(list(ids))

    # 参考: 与 shrink 相同的 keep 选择(_combined_scores: act * down 行 L1)
    base = dict(fp)
    for k, v in q.items():
        base[k] = np.asarray(v.dequantize(), dtype="float32")
    ref = dict(base)
    for li in range(L):
        pre = f"model.layers.{li}."
        scores = SH._combined_scores(q, pre, li, act_scores=act)
        keep = sorted(np.argsort(scores)[::-1][:int(INTER * 0.75)].tolist())
        drop_g = [j for j in range(INTER) if j not in set(keep)]
        gu = ref[pre + "mlp.gate_up_proj.weight"].copy()
        gu[:, drop_g] = 0.0
        gu[:, [INTER + j for j in drop_g]] = 0.0
        ref[pre + "mlp.gate_up_proj.weight"] = gu
        dw = ref[pre + "mlp.down_proj.weight"].copy()
        dw[drop_g, :] = 0.0
        ref[pre + "mlp.down_proj.weight"] = dw
    lg_m, _ = _model(cfg, ref).forward(list(ids))
    rel = float(np.abs(np.asarray(lg_p) - np.asarray(lg_m)).max()
                / (np.abs(np.asarray(lg_m)).max() + 1e-12))
    ok("激活感知剪枝 == 同 keep 置零参考", rel < 1e-4, f"rel={rel:.2e}")


def test_plan_shrink():
    per_layer_ffn = (D * 2 * INTER + INTER * D) // 2
    per_layer_attn = (D * 64 + D * D) // 2
    embed = V * D // 2
    total = embed + L * (per_layer_ffn + per_layer_attn)
    plan = SH.plan_shrink(
        {"model.layers.0.mlp.gate_up_proj.weight": per_layer_ffn},
        total, L, INTER, D)
    ok("目标可达返回方案", plan is not None and plan["bytes"] <= total,
       f"{plan}")
    # 目标 90%: 应选温和组合(prune 优先于丢层, 保留字节尽量多)
    plan1 = SH.plan_shrink(
        {"model.layers.0.mlp.gate_up_proj.weight": per_layer_ffn,
         "model.layers.0.self_attn.qkv_proj.weight": per_layer_attn},
        int(total * 0.9), L, INTER, D)
    ok("90% 预算选温和方案", plan1 is not None
       and plan1["drop_layers"] <= 1 and plan1["prune_ffn"] <= 0.3,
       f"{plan1}")
    plan2 = SH.plan_shrink(
        {"model.layers.0.mlp.gate_up_proj.weight": per_layer_ffn,
         "model.embed_tokens.weight": embed},
        embed - 1, L, INTER, D)
    ok("目标不可达返回 None", plan2 is None)


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.26 shrink 回归")
    test_prune_matches_reference()
    test_probe_forward_matches_engine()
    test_act_aware_scores()
    test_shrink_config_and_bytes()
    test_drop_layers()
    test_perplexity_and_corpus()
    test_plan_shrink()
    print(f"\n全部通过 ({PASS} 项)")
