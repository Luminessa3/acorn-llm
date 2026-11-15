"""
acorn.shrink — 把模型变小（"越小越好"）
=========================================
思路: 现在的行业默认是"模型越大越好"。Acorn 反过来做: 在**可接受的质量损失**内
把文件做到最小, 并给出**可复现的质量报告**。

两个杠杆（都作用在 int4 压缩态容器上, 不需要 fp32 副本）:
  1. FFN 神经元剪枝: 砍掉 gate/up 的不重要通道 + down 的对应列
     -> 每层的 gate_up/down 字节按比例减少
  2. 丢层: 去掉冗余的 transformer 层(按"残差改变量"排序, 改变量小的最冗余)

质量报告: 用校准集对比 原模型 vs 缩后模型 的
  - KL 散度(logits 分布)
  - top-1 一致率
  - 每 token 字节数变化

命令行:
  acorn shrink --model in.acorn --out small.acorn --target-mb 2000
  acorn shrink --model in.acorn --out small.acorn --prune-ffn 0.5 --drop-layers 6
"""
from __future__ import annotations

import math
import os

from . import _ops as ops

if ops.HAS_NUMPY:
    import numpy as _np

__all__ = ["shrink", "plan_shrink", "quality_report", "layer_redundancy"]


# --------------------------------------------------------------------------
# 工具: int4 块布局的通道裁剪
# --------------------------------------------------------------------------

def _block_bytes(t):
    """每个输出通道的字节数(= in_dim/2)。"""
    return len(t.packed) // max(1, len(t.scales))


def _take_channels(t, keep_idx, axis):
    """从 int4 块布局张量里挑出 keep_idx 这些通道, 返回新的 Int4Tensor。

    axis=1: 通道在第 2 维(块布局 (in, out), 如 gate_up_proj)
    axis=0: 通道在第 1 维(块布局 (inter, out), 如 down_proj)
    """
    from .pack import Int4Tensor
    rb = _block_bytes(t)
    packed = t.packed
    scales = list(t.scales)
    n_out = len(scales)
    if axis == 1:
        # 每通道一个块, 顺序即通道顺序 -> 直接按索引取
        sel = [packed[i * rb:(i + 1) * rb] for i in keep_idx]
        new_scales = [scales[i] for i in keep_idx]
        new_packed = b"".join(sel)
        return Int4Tensor(new_packed, new_scales, t.in_dim, len(keep_idx),
                          gatherable=False, bits=t.bits)
    else:
        # axis=0: 通道是"行"(块序列), 但通道数 = in_dim, 块数 = out_dim
        # down_proj: 逻辑 (inter, out), 块按 out 通道排 -> 通道在块序列的间隔上
        # 实际块布局对 (in, out) 矩阵: 第 c 个块 = 输出通道 c
        # down 的 in_dim=inter(被剪的通道), out_dim=hidden
        # 我们剪的是 down 的【输入通道】(即 inter 维) -> 需要按 in 维裁剪块内容
        # 块内字节按 in_dim/2 排布, 剪 in 通道 = 剪块内的一半
        raise NotImplementedError("axis=0 需要块内重排, 用专门的 ffn 剪枝路径")


def _ffn_prune_layer(gate_up, down, keep_idx):
    """剪一层 FFN: gate_up (in, 2*inter) + down (inter, out) -> 更小的一对。

    gate_up 的块序列: [gate 0..inter-1, up 0..inter-1]
    down 的块序列: 块 c = 输出通道 c(hidden), 块内按 in(inter) 排布
      -> 剪 down 的输入通道 = 剪【块内】的 inter 维, 不是整块 -> 需要块内重排
    """
    from .pack import Int4Tensor
    rb_g = _block_bytes(gate_up)
    half = gate_up.out_dim // 2          # 中间维数量(不是 in_dim!)
    packed_g = gate_up.packed
    scales_g = list(gate_up.scales)
    n_scales = len(scales_g)          # = 2*inter
    # gate 块: [0, half), up 块: [half, n_scales)
    gate_sel = [packed_g[i * rb_g:(i + 1) * rb_g] for i in keep_idx]
    up_sel = [packed_g[(half + i) * rb_g:(half + i + 1) * rb_g] for i in keep_idx]
    new_packed = b"".join(gate_sel + up_sel)
    new_scales = [scales_g[i] for i in keep_idx] + [scales_g[half + i] for i in keep_idx]
    new_gate_up = Int4Tensor(new_packed, new_scales, gate_up.in_dim,
                             2 * len(keep_idx), gatherable=False, bits=gate_up.bits)

    # down: (inter, out) 块布局, 块 c = 输出通道 c, 块内按 in(inter) 排布
    # 每个字节装 2 个 in 通道(低 nibble = 偶数通道, 高 nibble = 奇数通道)
    # -> 按 keep 顺序重新打包每个输出块的 in 维
    rb_d = _block_bytes(down)
    packed_d = down.packed
    keep_sorted = sorted(keep_idx)
    new_packed_d = bytearray()
    for c in range(down.out_dim):
        blk = packed_d[c * rb_d:(c + 1) * rb_d]
        nibs = bytearray()
        for j in keep_sorted:
            b = blk[j >> 1]
            nibs.append((b >> (4 if (j & 1) else 0)) & 0x0F)
        # 每 2 个 nibble 打包成 1 字节(低 nibble 在前)
        for t in range(0, len(nibs), 2):
            lo = nibs[t]
            hi = nibs[t + 1] if t + 1 < len(nibs) else 0
            new_packed_d.append(lo | (hi << 4))
    new_down = Int4Tensor(bytes(new_packed_d), list(down.scales),
                          len(keep_sorted), down.out_dim, gatherable=False,
                          bits=down.bits)
    return new_gate_up, new_down


def _ffn_scores(gate_up, down):
    """每个 FFN 通道的重要性: ||gate 行|| + ||up 行|| (int4 解包后计算)。

    gate/up 在 gate_up 的块里: gate 块 0..half-1, up 块 half..2*half-1
    (half = 中间维数量 = out_dim/2, 注意不是 in_dim!)
    每个块是 in_dim 个 int4 值(每字节 2 个) -> 行范数用 L1 近似 L2, 够排序
    """
    rb = _block_bytes(gate_up)
    half = gate_up.out_dim // 2
    packed = gate_up.packed
    scales = _np.asarray(gate_up.scales, dtype="float64")
    scores = _np.zeros(half, dtype="float64")
    for j in range(half):
        s = 0.0
        for c in (j, half + j):                  # gate 块 j + up 块 j
            b = packed[c * rb:(c + 1) * rb]
            arr = _np.frombuffer(b, dtype=_np.uint8)
            lo = _nib_mag((arr & 0x0F).astype(_np.int16))
            hi = _nib_mag((arr >> 4).astype(_np.int16))
            s += (lo.astype("float64").sum() + hi.astype("float64").sum()) \
                * scales[c]
        scores[j] = s
    return scores


def _nib_mag(z):
    """int4 nibble(无符号 0..15) -> 量化幅度 |q|。

    编码是补码低 4 位: q ∈ [-8,7], z = q & 0xF -> |q| = min(z, 16-z)。
    (注意不是 |z-8|: z=0 是零权, z=15 是 -1)
    """
    return _np.minimum(z, 16 - z)


def _down_row_l1(down, chunk_blocks=256):
    """down_proj 每个 FFN 神经元(输入通道)的行 L1 (scale 加权)。

    down 逻辑 (inter, d): 行 j 的值分散在所有块里(块 c 的第 j 个 nibble)。
    |w_cj| = |q_cj| * scale_c -> 行 L1_j = sum_c |q_cj| * scale_c。
    分块累积, 8B 级张量也不会物化整个解量化矩阵。
    """
    inter = down.in_dim
    out_dim = down.out_dim
    rb = (inter + 1) // 2                      # 每块字节数
    scales = _np.asarray(down.scales, dtype="float64")
    total = _np.zeros(inter, dtype="float64")
    for c0 in range(0, out_dim, chunk_blocks):
        c1 = min(c0 + chunk_blocks, out_dim)
        buf = _np.frombuffer(down.packed, dtype=_np.uint8,
                             count=(c1 - c0) * rb, offset=c0 * rb)
        lo = _nib_mag((buf & 0x0F).astype(_np.int16))
        hi = _nib_mag((buf >> 4).astype(_np.int16))
        nib = _np.empty(len(buf) * 2, dtype=_np.int16)
        nib[0::2] = lo
        nib[1::2] = hi
        grid = nib.reshape(c1 - c0, -1).astype("float64")[:, :inter]
        total += (grid * scales[c0:c1, None]).sum(axis=0)
    return total


def ffn_act_scores(model, ids_list, max_tokens=96, verbose=False):
    """激活感知重要性: 在校准前向里统计每层 E[|act_j|]。

    比纯权重幅度准确得多: 权重大但几乎不被激活的通道可以安全剪掉。
    返回 {layer_idx: ndarray(inter)}; ids_list 建议多条、互不重复。
    """
    out = _probe_forward(model, ids_list, want_act=True,
                         max_tokens=max_tokens, verbose=verbose)
    return out["act"]


def _combined_scores(tensors, pre, li, act_scores=None):
    """重要性打分: 有激活统计用 E[|act_j|]*||down_j||, 否则退回纯权重幅度。"""
    gate_up = tensors[pre + "mlp.gate_up_proj.weight"]
    down = tensors[pre + "mlp.down_proj.weight"]
    if act_scores and li in act_scores:
        return act_scores[li] * _down_row_l1(down)
    return _ffn_scores(gate_up, down)


# --------------------------------------------------------------------------
# 层冗余度(残差改变量): 越小越冗余, 越适合丢
# --------------------------------------------------------------------------

def layer_redundancy(model, ids):
    """测每层的"残差改变量" ||x_out - x_in|| / ||x_in||。

    改变量小 = 该层几乎不改表征 = 冗余 = 可丢。
    """
    out = _probe_forward(model, [ids], want_redundancy=True)
    return out["redundancy"]


def _probe_forward(model, ids_list, want_act=False, want_redundancy=False,
                   max_tokens=96, verbose=False, want_logits=False):
    """共享校准前向 —— 与 LlamaModel.forward 语义一致。

    手写(而非调 forward)的原因: 要拿每层 FFN 中间激活/残差, 而引擎前向
    不暴露它们。语义必须逐项对齐, 否则校准分布失真(历史上栽过:
    漏了 Qwen 的 QKV 偏置 -> 激活全错 -> 剪枝排序全错):
      - 融合 QKV(+Qwen 偏置) / 分离 q,k,v(+各自偏置)
      - qk_norm(Qwen3) / GeGLU(Gemma) / 滑窗注意力(cfg 配置)
    返回 {"act": {li: E[|act_j|]}, "redundancy": [{layer, rel_change}],
          "logits": 末条序列末位 logits(调试对拍用)}
    """
    import numpy as np
    cfg = model.config
    p = model.params
    H = cfg.num_attention_heads
    kvh = cfg.num_key_value_heads
    n_rep = H // kvh
    hd = cfg.head_dim
    geglu = getattr(cfg, "activation", "silu") == "geglu"

    act_sum, act_cnt = {}, 0
    red_sum, red_cnt = {}, 0
    logits_last = None
    for ids in ids_list:
        ids = list(ids)[:max_tokens]
        n = len(ids)
        if n < 2:
            continue
        x = np.asarray(model._embed(ids), dtype="float32")
        pos_list = list(range(n))
        qpos = np.asarray(pos_list)[:, None]
        kpos = np.arange(n)[None, :]
        for li in range(cfg.num_hidden_layers):
            pre = f"model.layers.{li}."
            x_in = x if want_redundancy else None
            h = model._rms_norm(x, p[pre + "input_layernorm.weight"],
                                cfg.rms_norm_eps)
            if pre + "self_attn.qkv_proj.weight" in p:
                qkv = np.asarray(
                    model._linear(h, p[pre + "self_attn.qkv_proj.weight"]),
                    dtype="float32")
                dq, dk = H * hd, kvh * hd
                q, k, v = qkv[:, :dq], qkv[:, dq:dq + dk], \
                    qkv[:, dq + dk:]
                bqkv = model._get_opt(pre + "self_attn.qkv_proj.bias")
                if bqkv is not None:                  # Qwen 系偏置!
                    bqkv = np.asarray(bqkv, dtype="float32")
                    q = q + bqkv[:dq]
                    k = k + bqkv[dq:dq + dk]
                    v = v + bqkv[dq + dk:]
            else:
                q = np.asarray(model._linear(
                    h, p[pre + "self_attn.q_proj.weight"]), dtype="float32")
                k = np.asarray(model._linear(
                    h, p[pre + "self_attn.k_proj.weight"]), dtype="float32")
                v = np.asarray(model._linear(
                    h, p[pre + "self_attn.v_proj.weight"]), dtype="float32")
                for nm, arr in (("q_proj", q), ("k_proj", k), ("v_proj", v)):
                    b = model._get_opt(pre + f"self_attn.{nm}.bias")
                    if b is not None:
                        arr += np.asarray(b, dtype="float32")
            if cfg.qk_norm:
                qn = model._get_opt(pre + "self_attn.q_norm.weight")
                kn = model._get_opt(pre + "self_attn.k_norm.weight")
                if qn is not None:
                    q = model._qk_norm(q, H, qn, cfg.rms_norm_eps)
                if kn is not None:
                    k = model._qk_norm(k, kvh, kn, cfg.rms_norm_eps)
            q = model._rope(q, pos_list, H)
            k = model._rope(k, pos_list, kvh)
            qq = q.reshape(n, H, hd)
            kk = k.reshape(n, kvh, hd)
            vv = v.reshape(n, kvh, hd)
            if n_rep > 1:
                kidx = np.arange(H) // n_rep
                kk = kk.take(kidx, axis=1)
                vv = vv.take(kidx, axis=1)
            sc = np.einsum("thd,mhd->thm", qq, kk) / math.sqrt(hd)
            causal = (kpos <= qpos)
            win = model._layer_window(li)
            if win:                                   # Gemma 滑窗
                causal = causal & ((qpos - kpos) < win)
            sc = np.where(causal[:, None, :], sc, -1e9)
            sc = sc - sc.max(-1, keepdims=True)
            pr = np.exp(sc)
            pr /= pr.sum(-1, keepdims=True)
            ctx = np.einsum("thm,mhd->thd", pr, vv).reshape(n, -1)
            x = x + model._linear(ctx, p[pre + "self_attn.o_proj.weight"])
            h2 = model._rms_norm(x, p[pre + "post_attention_layernorm.weight"],
                                 cfg.rms_norm_eps)
            inter = cfg.intermediate_size
            if pre + "mlp.gate_up_proj.weight" in p:
                gu = np.asarray(
                    model._linear(h2, p[pre + "mlp.gate_up_proj.weight"]),
                    dtype="float32")
                gate, up = gu[:, :inter], gu[:, inter:2 * inter]
            else:
                gate = np.asarray(
                    model._linear(h2, p[pre + "mlp.gate_proj.weight"]),
                    dtype="float32")
                up = np.asarray(model._linear(
                    h2, p[pre + "mlp.up_proj.weight"]), dtype="float32")
            if geglu:
                act = (0.5 * gate * (1.0 + np.tanh(
                    0.7978845608 * (gate + 0.044715 * gate ** 3)))) * up
            else:
                with _np.errstate(over="ignore"):
                    act = (gate / (1.0 + _np.exp(-gate))) * up
            if want_act:
                a = np.abs(act).sum(axis=0)
                act_sum[li] = act_sum.get(li, 0) + a.astype("float64")
            x = x + model._linear(act, p[pre + "mlp.down_proj.weight"])
            if want_redundancy:
                denom = float(np.sqrt((x_in ** 2).sum())) + 1e-9
                delta = float(np.sqrt(((x - x_in) ** 2).sum()))
                li_s, li_c = red_sum.get(li, (0.0, 0))
                red_sum[li] = (li_s + delta / denom, li_c + 1)
        if want_logits:
            xn = model._rms_norm(x, p["model.norm.weight"], cfg.rms_norm_eps)
            head = model._get_opt("lm_head.weight")
            if head is None:
                head = p["model.embed_tokens.weight"]
            lg = np.asarray(model._linear(xn[-1:], head), dtype="float32")
            sc_cap = getattr(cfg, "final_logit_softcapping", None)
            if sc_cap:
                lg = sc_cap * np.tanh(lg / sc_cap)
            logits_last = lg[0]
        act_cnt += n
        if verbose:
            print(f"  [shrink] 校准 {act_cnt} tokens", flush=True)
    return {
        "act": ({li: v / act_cnt for li, v in act_sum.items()} if act_cnt else {}),
        "redundancy": ([{"layer": li, "rel_change": s / max(c, 1)}
                        for li, (s, c) in sorted(red_sum.items())]
                       if red_sum else []),
        "logits": logits_last,
    }

# --------------------------------------------------------------------------
# 压缩主流程
# --------------------------------------------------------------------------

def shrink(tensors, config, prune_ffn=0.0, drop_layers=(), verbose=True,
           act_scores=None):
    """在 int4 容器上剪枝 + 丢层。

    tensors: {name: Int4Tensor | ndarray}
    config:  模型配置 dict(会被更新: n_layers / intermediate_size)
    act_scores: 激活感知重要性 {layer: ndarray(inter)}(见 ffn_act_scores)。
      给定时用 E[|act_j|]*||down_j|| 排序(推荐), 否则退回纯权重幅度。
    返回 (new_tensors, new_config, report)
    """
    from .pack import Int4Tensor
    new = dict(tensors)
    cfg = dict(config)
    report = {"pruned_ffn": 0.0, "dropped_layers": list(drop_layers),
              "layers": [], "bytes_before": 0, "bytes_after": 0}

    def total_bytes(ts):
        s = 0
        for v in ts.values():
            if isinstance(v, Int4Tensor):
                s += v.nbytes()
            else:
                try:
                    s += int(v.nbytes)
                except Exception:
                    pass
        return s

    report["bytes_before"] = total_bytes(new)

    # ---- 1) FFN 剪枝 ----
    if prune_ffn > 0:
        layers = sorted({int(k.split(".")[2]) for k in new
                         if k.startswith("model.layers.")})
        for li in layers:
            pre = f"model.layers.{li}."
            gu = new.get(pre + "mlp.gate_up_proj.weight")
            dw = new.get(pre + "mlp.down_proj.weight")
            if not isinstance(gu, Int4Tensor) or not isinstance(dw, Int4Tensor):
                continue
            scores = _combined_scores(new, pre, li, act_scores=act_scores)
            # 中间维数量 = gate_up 的输出通道的一半（不是 in_dim!）
            inter = gu.out_dim // 2
            k = max(1, int(inter * (1.0 - prune_ffn)))
            keep = sorted(_np.argsort(scores)[::-1][:k].tolist())
            new_gu, new_dw = _ffn_prune_layer(gu, dw, keep)
            new[pre + "mlp.gate_up_proj.weight"] = new_gu
            new[pre + "mlp.down_proj.weight"] = new_dw
            report["layers"].append({"layer": li, "kept": k, "of": inter})
        # 容器里的键是 ffn_dim（见 LlamaConfig.to_dict），两个都写上以防万一
        if report["layers"]:
            kept = report["layers"][0]["kept"]
            cfg["ffn_dim"] = kept
            cfg["intermediate_size"] = kept
        report["pruned_ffn"] = prune_ffn

    # ---- 2) 丢层(并重编号) ----
    if drop_layers:
        drop = set(int(x) for x in drop_layers)
        keep_layers = sorted({int(k.split(".")[2]) for k in new
                              if k.startswith("model.layers.")} - drop)
        remap = {old: i for i, old in enumerate(keep_layers)}
        rebuilt = {}
        for name, v in new.items():
            parts = name.split(".")
            if len(parts) > 2 and parts[0] == "model" and parts[1] == "layers":
                old = int(parts[2])
                if old in drop:
                    continue
                parts[2] = str(remap[old])
                name = ".".join(parts)
            rebuilt[name] = v
        new = rebuilt
        cfg["n_layers"] = len(keep_layers)
        report["dropped_layers"] = sorted(drop)

    report["bytes_after"] = total_bytes(new)
    if verbose:
        b0, b1 = report["bytes_before"], report["bytes_after"]
        print(f"  [shrink] {b0/1e6:.1f} MB -> {b1/1e6:.1f} MB "
              f"(省 {(1-b1/max(b0,1))*100:.1f}%)")
        if report["layers"]:
            k0 = report["layers"][0]
            print(f"  [shrink] FFN 剪枝: 每层保留 {k0['kept']}/{k0['of']} 通道")
        if report["dropped_layers"]:
            print(f"  [shrink] 丢层: {report['dropped_layers']} "
                  f"(剩 {cfg.get('n_layers')} 层)")
    return new, cfg, report


def plan_shrink(model_bytes, target_bytes, n_layers, inter, hidden, ffns=(),
                drop_candidates=()):
    """给定目标字节数, 搜一个 (剪枝比例, 丢层数) 方案。

    字节估算:
      每层 FFN 字节 = (hidden*2*inter + inter*hidden) / 2   (int4 = 0.5 B/param)
      注意力字节 = (hidden*3*kv_hidden + hidden*hidden) / 2
      嵌入/头 = vocab*hidden/2 (tied 时算一次)
    """
    ff = ffns or ("model.layers.0.mlp.gate_up_proj.weight",)
    per_layer_ffn = 0
    for name in ff:
        t = model_bytes.get(name)
        if t is not None:
            per_layer_ffn += t
    per_layer_attn = 0
    for name in model_bytes:
        if "self_attn" in name and "mlp" not in name:
            per_layer_attn += model_bytes[name]
    embed = 0
    for name in model_bytes:
        if "embed_tokens" in name:
            embed = model_bytes[name]
    best = None
    for prune in (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7):
        for drop in range(0, min(n_layers, 24) + 1):
            size = embed + (n_layers - drop) * (per_layer_ffn * (1 - prune)
                                                + per_layer_attn)
            if size <= target_bytes:
                # 预算内质量损失最小: 保留字节数最多(体积最大);
                # 并列时优先少丢层(丢整层通常比温和剪枝伤害大)
                if (best is None or size > best[0] + 1e-9
                        or (abs(size - best[0]) <= 1e-9 and drop < best[2])):
                    best = (size, prune, drop)
    if best is None:
        return None
    return {"bytes": best[0], "prune_ffn": best[1], "drop_layers": best[2]}


# --------------------------------------------------------------------------
# 质量报告
# --------------------------------------------------------------------------

# 校准语料：多样、不重复。
# 重要：语料一旦重复同段落，模型会学会"抄写"，困惑度会假性暴跌（基线 2.08
# 就是这么来的），导致质量指标失真。这里用互不重复的短句拼一段长文本。
CALIB_CORPUS = (
    "深度学习是机器学习的一个重要分支，它使用多层神经网络来学习数据的表示。"
    "反向传播算法根据损失函数对每个参数求梯度，从而在训练过程中不断调整权重。"
    "卷积网络擅长处理图像，空间卷积核可以在局部邻域内提取边缘与纹理特征。"
    "循环网络利用隐藏状态传递时间信息，但长序列上的梯度衰减限制了其表现。"
    "注意力机制让序列中的任意两个位置直接建立联系，成为现代大模型的基础结构。"
    "缩放点积注意力把查询与键的相似度除以维度平方根，以稳定梯度的数值范围。"
    "多头注意力把表示投影到多个子空间并行计算，使模型能关注不同的语义关系。"
    "残差连接让梯度可以直接回传到浅层，是深层网络能被训练的前提之一。"
    "层归一化把每个样本的特征归一到稳定的分布，缓解深层训练的不稳定问题。"
    "位置编码为没有顺序概念的注意力机制补充了序列的先后信息。"
    "预训练语料覆盖了百科、书籍、代码和新闻，使得模型获得了广泛的通用知识。"
    "指令微调用人工构造的问答对教会模型按照人的意图组织回答。"
    "上下文长度决定了模型一次能处理多少信息，长上下文的显存开销随层数线性增长。"
    "键值缓存把已经计算过的注意力键和值保存下来，避免重复前向计算。"
    "分组查询注意力让多个查询头共享同一组键值头，在不显著损失质量的前提下节省显存。"
    "量化把权重映射到更少的比特位，用精度换存储空间和计算带宽。"
    "四比特权重每个参数只需要半个字节，一百亿参数模型因此可以放进十吉字节以内。"
    "矩阵乘法的算术强度决定了它更偏向计算受限还是带宽受限。"
    "批量大小影响并行度，太小的批量无法充分利用矩阵处理单元。"
    "推理时的首字延迟主要来自预填充，逐字延迟取决于每步解码的速度。"
    "批处理推理把多个请求合并计算，在吞吐量和响应速度之间取得平衡。"
    "GPU 的浮点吞吐远高于 CPU，但显存容量往往成为部署的硬约束。"
    "树莓派的处理器性能有限，却可以通过合适的量化方案运行小型语言模型。"
    "云计算提供了弹性算力，但本地部署可以完全掌控数据不出机器。"
    "The transformer architecture replaced recurrence in most language tasks."
    "Training large models requires careful memory scheduling across devices."
    "A small model running on your own machine keeps your data private."
)


def perplexity(model, text, tok=None, max_tokens=512):
    """模型在文本上的困惑度(越小越好) —— 比 top1 一致率更可解释。"""
    import numpy as np
    if tok is not None:
        ids = list(tok.encode(text, allow_special=True))[:max_tokens]
    else:
        ids = [1, 2, 3]
    if len(ids) < 2:
        return float("nan")
    logits = model._forward_collect(list(ids), None)
    logits = np.asarray(logits, dtype="float64")
    lg = logits[:-1]
    tgt = np.asarray(ids[1:], dtype="int64")
    mx = lg.max(axis=-1, keepdims=True)
    logp = lg - mx - np.log(np.exp(lg - mx).sum(axis=-1, keepdims=True))
    nll = -logp[np.arange(len(tgt)), tgt].mean()
    return float(np.exp(nll))


def quality_report(model_a, model_b, prompts, tok=None, corpus=None):
    """对比两个模型的输出质量: KL 散度 + top-1 一致率 + 困惑度。

    model_a: 原模型(LlamaModel)
    model_b: 缩后模型
    prompts: 校准文本列表
    corpus: 可选, 用于算困惑度的长文本
    """
    import numpy as np
    kls, agree, n = 0.0, 0, 0
    for text in prompts:
        ids = tok.encode(text, allow_special=True) if tok else [1, 2, 3]
        la, _ = model_a.forward(list(ids))
        lb, _ = model_b.forward(list(ids))
        pa = np.exp(np.asarray(la, dtype="float64") - np.asarray(la, "float64").max())
        pa /= pa.sum()
        pb = np.exp(np.asarray(lb, dtype="float64") - np.asarray(lb, "float64").max())
        pb /= pb.sum()
        kl = float((pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12))).sum())
        kls += kl
        agree += int(np.argmax(la) == np.argmax(lb))
        n += 1
    n = max(n, 1)
    out = {"kl": kls / n, "top1_agreement": agree / n, "n": n}
    if corpus:
        out["ppl_before"] = perplexity(model_a, corpus, tok)
        out["ppl_after"] = perplexity(model_b, corpus, tok)
    return out
