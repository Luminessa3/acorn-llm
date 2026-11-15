"""
acorn.autobit — 动态混合位宽量化 (AutoBit)
=============================================
问题: 统一 INT4 对所有层一视同仁，但实测敏感度跨度可达 **10^5 倍**
     （LLaMA 中 o_proj / 首层极敏感，q_proj / k_proj 几乎无损）。
     统一降位宽 = 在敏感层白白损失质量；在冗余层浪费字节。

AutoBit 目标: **在字节预算下最小化质量损失**

    min Σ_l  S_l · q(bits_l)     s.t.   Σ_l bytes(bits_l) ≤ 预算

  S_l     : 第 l 层敏感度（fp32 vs 量化后输出的 KL 散度，实测）
  q(bits) : 该位宽的相对质量代价因子
  bytes() : 每参数字节数

贪心求解: 从默认档出发，按"每字节带来的质量收益"排序，
         依次升级最值得的层，直到预算用尽。

档位（与内核/容器实现严格对齐）:
  int4   0.5 B/参数   原生 SIMD 内核, 快, 质量因子 1.00  ← 默认档
  fp32   4.0 B/参数   几乎无损,    质量因子 0.02          ← 保敏感层

真实模型的敏感层通常只占 5-15%，用 fp32 保住它们，
在**总字节数几乎不变**的前提下把质量拉回来 —— 这就是 AutoBit 的价值。
"""
from __future__ import annotations

import math

from . import _ops as ops

if ops.HAS_NUMPY:
    import numpy as _np


# 档位: (位宽标识, 每参数字节数, 质量代价因子)
#   int4  0.5 B/参数  原生 SIMD 内核, 快   —— 默认档
#   int8  1.0 B/参数  存储压缩为 int8, 加载时反量化(fp32 内存) —— 中间档
#   fp32  4.0 B/参数  几乎无损 —— 保最敏感层
TIERS = [("int4", 0.5, 1.00), ("int8", 1.0, 0.02), ("fp32", 4.0, 0.005)]
DEFAULT_TIER = "int4"


# --------------------------------------------------------------------------
# 敏感度打分
# --------------------------------------------------------------------------

def _softmax_probs(logits):
    if ops.HAS_NUMPY:
        arr = _np.asarray(logits, dtype="float64")
        z = arr - arr.max(axis=-1, keepdims=True)
        e = _np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)
    out = []
    for row in logits:
        mx = max(row)
        e = [math.exp(v - mx) for v in row]
        s = sum(e)
        out.append([v / s for v in e])
    return out


def kl_divergence(p_logits, q_logits):
    """KL(P || Q)。支持 (n, V) 矩阵或 (V,) 单行。"""
    p = _softmax_probs(p_logits)
    q = _softmax_probs(q_logits)
    # 一维输入 -> 包成单行（numpy 标量无 __len__，行数组有）
    if len(p) and not hasattr(p[0], "__len__"):
        p, q = [p], [q]
    total = 0.0
    for pr, qr in zip(p, q):
        for a, b in zip(pr, qr):
            if a > 1e-12:
                total += a * (math.log(a) - math.log(max(b, 1e-12)))
    return total / max(len(p), 1)


# --------------------------------------------------------------------------
# 位宽分配（在字节预算下最小化质量损失）
# --------------------------------------------------------------------------

def allocate_tiers(sensitivity: dict, params_per_layer: dict,
                    budget_bytes_per_param: float = 0.60,
                    tiers=TIERS, default: str = DEFAULT_TIER):
    """贪心分配每层的位宽档位。

    sensitivity:     {name: KL 散度}
    params_per_layer: {name: 参数量}
    budget_bytes_per_param: 允许的平均字节/参数
    返回 {name: tier_name}
    """
    if not sensitivity:
        return {}
    tier_by_name = {t[0]: t for t in tiers}
    # 起始: 全部默认档
    choice = {n: default for n in sensitivity}
    base_bytes = sum(params_per_layer.get(n, 0) * tier_by_name[default][1]
                     for n in choice)
    total_params = sum(params_per_layer.get(n, 0) for n in choice) or 1

    def total_bytes(c):
        return sum(params_per_layer.get(n, 0) * tier_by_name[c[n]][1] for n in c)

    def total_cost(c):
        return sum(sensitivity[n] * tier_by_name[c[n]][2] for n in c)

    # ---- 升级阶段: 把最值得的层升到更高档位 ----
    # 按"每字节质量收益"从高到低逐个尝试, 装得下就装（贪心 knapsack）
    while True:
        cur_bytes = total_bytes(choice)
        cands = []
        for n in choice:
            cur_tier = tier_by_name[choice[n]]
            for tname, tbytes, tq in tiers:
                if tbytes <= cur_tier[1]:
                    continue                      # 只考虑更大档位
                d_bytes = (tbytes - cur_tier[1]) * params_per_layer.get(n, 0)
                d_cost = (tq - cur_tier[2]) * sensitivity[n]   # 负 = 质量提升
                if d_cost >= 0:
                    continue                      # 没有质量收益
                if cur_bytes + d_bytes > budget_bytes_per_param * total_params:
                    continue                      # 装不下（试下一个更便宜的）
                cands.append(((-d_cost) / max(d_bytes, 1), n, tname, d_bytes))
        if not cands:
            break
        cands.sort(reverse=True)
        _, n, tname, d_bytes = cands[0]
        choice[n] = tname
    return choice


def plan_from_sensitivity(sensitivity: dict, params_per_layer: dict,
                          budget_bytes_per_param: float = 0.60,
                          tiers=TIERS, default: str = DEFAULT_TIER):
    """生成完整计划（含统计）。"""
    choice = allocate_tiers(sensitivity, params_per_layer,
                            budget_bytes_per_param, tiers, default)
    groups = {}
    for name, t in choice.items():
        groups.setdefault(t, []).append(name)
    total_params = sum(params_per_layer.get(n, 0) for n in choice) or 1
    bytes_total = sum(params_per_layer.get(n, 0) *
                      ({t[0]: t for t in tiers}[choice[n]][1]) for n in choice)
    return {
        "tiers": choice,
        "groups": groups,
        "avg_bytes_per_param": bytes_total / total_params,
        "budget_bytes_per_param": budget_bytes_per_param,
        "sensitivity": sensitivity,
        "quality_cost": sum(sensitivity[n] * ({t[0]: t for t in tiers}[choice[n]][2])
                          for n in choice),
    }


def format_plan(plan: dict) -> str:
    lines = [f"AutoBit 计划: 平均 {plan['avg_bytes_per_param']:.3f} B/参数 "
             f"(预算 {plan['budget_bytes_per_param']:.3f})"]
    for tier, names in sorted(plan["groups"].items()):
        lines.append(f"  {tier:5s}: {len(names):3d} 层")
    return "\n".join(lines)
