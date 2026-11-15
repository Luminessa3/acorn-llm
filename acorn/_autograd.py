"""
acorn._autograd — 微型自动微分引擎 (L2 计算图层)
====================================================
对应 RUNTIME_PLAN.md §2 的 L2 层。

设计:
  - Node 持有 data + parents[(parent, vjp), ...]，反向传播沿拓扑序收集梯度;
  - 所有 op 采用 duck-typing: 输入含 Node 则构图，输入纯数据则直接算数值。
    => 模型代码只需写一遍，训练走 autograd 图，推理走纯数值路径。
  - 同一参数出现在多条路径（如 weight tying）时梯度自动累加。

已实现的可微节点:
  matmul / transpose / add / emul / scale / add_row / rms_norm(fused) /
  softmax_rows / causal_mask / gelu / index_rows(embedding) / concat_cols /
  cross_entropy(fused 标量)
"""
from __future__ import annotations

import math

from . import _ops as ops
from ._ops import HAS_NUMPY

if HAS_NUMPY:
    import numpy as _np


class Node:
    """计算图节点。data 为 ndarray / 嵌套 list / 标量 float。

    requires_grad=False 的节点（冻结参数）不进入反向图——
    当某 op 的全部输入都冻结/纯数值时，输出退化为纯数值，
    冻结子图自动跳过梯度计算（LoRA 只反传适配器分支）。
    """

    __slots__ = ("data", "parents", "grad", "requires_grad")

    def __init__(self, data, parents=(), requires_grad=True):
        self.data = data
        self.parents = parents  # tuple[(Node, callable(grad)->contribution)]
        self.grad = None
        self.requires_grad = requires_grad


def _val(x):
    return x.data if isinstance(x, Node) else x


def _wrap(value, *args):
    """若存在需要梯度的 Node 输入，包装为计算图节点；否则返回纯数值。"""
    parents = tuple((node, vjp) for node, vjp in args
                    if getattr(node, "requires_grad", True))
    if not parents:
        return value
    return Node(value, tuple(parents))


# --------------------------------------------------------------------------
# 基本可微算子
# --------------------------------------------------------------------------

def matmul(a, b):
    av, bv = _val(a), _val(b)
    out = ops.matmul(av, bv)
    hooks = []
    if isinstance(a, Node):
        bt = None  # 惰性在 vjp 内计算，保证使用 backward 时刻的旧值
        hooks.append((a, lambda g, _av=av, _bv=bv: ops.matmul(g, ops.transpose(_bv))))
    if isinstance(b, Node):
        hooks.append((b, lambda g, _av=av: ops.matmul(ops.transpose(_av), g)))
    return _wrap(out, *hooks)


def transpose(a):
    av = _val(a)
    out = ops.transpose(av)
    if not isinstance(a, Node):
        return out
    return _wrap(out, (a, lambda g: ops.transpose(g)))


def add(a, b):
    av, bv = _val(a), _val(b)
    out = ops.add(av, bv)
    hooks = []
    if isinstance(a, Node):
        hooks.append((a, lambda g: ops.copy_data(g)))
    if isinstance(b, Node):
        hooks.append((b, lambda g: ops.copy_data(g)))
    return _wrap(out, *hooks)


def emul(a, b):
    av, bv = _val(a), _val(b)
    out = ops.emul(av, bv)
    hooks = []
    if isinstance(a, Node):
        hooks.append((a, lambda g, _bv=bv: ops.emul(g, _bv)))
    if isinstance(b, Node):
        hooks.append((b, lambda g, _av=av: ops.emul(g, _av)))
    return _wrap(out, *hooks)


def scale(a, s: float):
    av = _val(a)
    out = ops.scale(av, s)
    if not isinstance(a, Node):
        return out
    return _wrap(out, (a, lambda g: ops.scale(g, s)))


def add_row(m, v):
    mv, vv = _val(m), _val(v)
    out = ops.add_row(mv, vv)
    hooks = []
    if isinstance(m, Node):
        hooks.append((m, lambda g: ops.copy_data(g)))
    if isinstance(v, Node):
        hooks.append((v, lambda g: ops.sum_rows(g)))
    return _wrap(out, *hooks)


def index_rows(m, idx):
    """embedding 查表: m (V,d) idx (n,) -> (n,d)。"""
    mv = _val(m)
    out = ops.index_rows(mv, idx)
    if not isinstance(m, Node):
        return out
    nrows = len(mv)
    return _wrap(out, (m, lambda g: ops.scatter_rows(nrows, idx, g)))


def slice_cols(m, start: int, width: int):
    """列切片 (m: (n, C) -> (n, width))，可微。

    真实模型的 q/k/v 是融合张量, 训练时必须切开 -> 需要可微切片。
    vjp: 把梯度放回原矩阵的对应列区间。
    """
    mv = _val(m)
    out = ops.slice_cols(mv, start, width)
    if not isinstance(m, Node):
        return out

    def vjp(g, _nrows=len(mv), _ncols=len(mv[0]), _start=start, _width=width):
        # 回填到【原矩阵的总宽度】(不是 start+width, 否则梯度形状会错)
        full = ops.zeros(_nrows, _ncols)
        return ops.add_cols(full, g, _start)

    return _wrap(out, (m, vjp))


def concat_cols(mats):
    vals = [_val(m) for m in mats]
    out = ops.concat_cols(vals)
    hooks = []
    start = 0
    for m, v in zip(mats, vals):
        width = len(v[0])
        if isinstance(m, Node):
            hooks.append((m, lambda g, _s=start, _w=width: ops.slice_cols(g, _s, _w)))
        start += width
    return _wrap(out, *hooks)


def softmax_rows(m):
    mv = _val(m)
    probs = ops.softmax_rows(mv)
    if not isinstance(m, Node):
        return probs
    n = len(probs)

    def vjp(g, _p=probs, _n=n):
        # dS = P * (dP - rowsum(dP*P))
        dot = ops.row_sum_axis1(ops.emul(g, _p))
        d = len(g[0])
        return ops.emul(_p, ops.sub(g, ops.broadcast_col(dot, d)))

    return _wrap(probs, (m, vjp))


def causal_mask(m):
    mv = _val(m)
    out = ops.causal_mask(mv)
    if not isinstance(m, Node):
        return out
    return _wrap(out, (m, lambda g: ops.emul(g, ops.mask_grad_like(g))))


def gelu(m):
    mv = _val(m)
    out = ops.gelu(mv)
    if not isinstance(m, Node):
        return out
    return _wrap(out, (m, lambda g: ops.emul(g, ops.gelu_grad(mv))))


def rope(x, positions, head_dim: int, style: str = "interleaved"):
    """RoPE 旋转位置编码（可微）。x: (n, head_dim)。

    旋转是正交变换：backward = 相同角度的逆旋转（vjp 用 inverse=True）。
    """
    xv = _val(x)
    out = ops.rope_apply(xv, positions, head_dim, style=style)
    if not isinstance(x, Node):
        return out
    return _wrap(out, (x, lambda g: ops.rope_apply(g, positions, head_dim,
                                                  inverse=True, style=style)))


def silu(x):
    """SiLU 激活（可微）。"""
    xv = _val(x)
    out = ops.silu(xv)
    if not isinstance(x, Node):
        return out
    return _wrap(out, (x, lambda g: ops.emul(g, ops.silu_grad(xv))))


def rms_norm(x, gamma, eps: float = 1e-5):
    """RMSNorm（LLaMA 式，无 bias）: y = x / rms(x) * gamma

    反向推导（逐行标量化）:
      r_i  = 1/sqrt(ms_i+eps),  ms_i = (1/d) sum_t x_it^2
      a_it = gy_it * gamma_t
      dr_i = sum_t a_it * x_it
      dx_it = r_i * a_it + (-0.5 * r_i^3 * dr_i) * (2/d) * x_it
    """
    xv, gv = _val(x), _val(gamma)
    n, d = len(xv), len(xv[0])
    ms = ops.row_meansq(xv)
    rstd = ops.rsqrt(ms, eps)
    xhat = ops.emul(xv, ops.broadcast_col(rstd, d))
    out = ops.emul(xhat, ops.broadcast_row(gv, n))

    hooks = []
    if isinstance(gamma, Node):
        hooks.append((gamma, lambda g, _xh=xhat: ops.sum_rows(ops.emul(g, _xh))))
    if isinstance(x, Node):
        def vjp_x(g, _x=xv, _r=rstd, _g=gv, _eps=eps):
            n = len(g)
            d = len(g[0])
            a = ops.emul(g, ops.broadcast_row(_g, n))          # (n,d)
            dr = ops.row_sum_axis1(ops.emul(a, _x))            # (n,)
            r3 = ops.emul_1d(ops.emul_1d(_r, _r), _r)          # r^3
            coef = ops.scale_1d(ops.emul_1d(r3, dr), -1.0 / d)  # -r^3*dr/d
            return ops.add(ops.emul(a, ops.broadcast_col(_r, d)),
                           ops.emul(_x, ops.broadcast_col(coef, d)))

        hooks.append((x, vjp_x))
    return _wrap(out, *hooks)


def cross_entropy(logits, targets):
    """融合交叉熵: logits (n,V) targets list[int] -> 标量 loss。

    反向: dlogits = (softmax(logits) - onehot) / n
    """
    lv = _val(logits)
    probs = ops.softmax_rows(lv)
    n = len(probs)
    if HAS_NUMPY and isinstance(probs, _np.ndarray):
        p = [float(probs[i, t]) for i, t in enumerate(targets)]
    else:
        p = [probs[i][t] for i, t in enumerate(targets)]
    loss_val = -sum(math.log(x + 1e-12) for x in p) / n

    def vjp(g, _p=probs, _t=targets, _n=n):
        d = ops.copy_data(_p)
        for i, t in enumerate(_t):
            d[i][t] -= 1.0
        return ops.scale(d, g / _n)

    if not isinstance(logits, Node):
        return loss_val
    return _wrap(loss_val, (logits, vjp))


# --------------------------------------------------------------------------
# 反向传播引擎
# --------------------------------------------------------------------------

def _accum(existing, contrib):
    """梯度累加: float 直接加，矩阵原地加（节省内存）。"""
    if existing is None:
        return contrib
    if isinstance(existing, float):
        return existing + contrib
    return ops.iadd(existing, contrib)


def backward(loss: Node) -> None:
    """从标量 loss 出发反向传播，梯度写入各可达节点的 .grad。"""
    # 迭代式后序 DFS（防深序列上递归爆栈）
    # 注意: seen/grads 必须以【Node 对象】为键, 不能用 id(node)——
    #   用 id 时临时 Node 会被回收, 新 Node 复用同一 id -> 梯度串味
    #   (真实模型训练时必现: 形状不同的梯度被累加到一起)
    topo, seen, stack = [], set(), [(loss, False)]
    while stack:
        node, processed = stack.pop()
        if processed:
            topo.append(node)
            continue
        if node in seen:
            continue
        seen.add(node)
        stack.append((node, True))
        for parent, _ in node.parents:
            if parent not in seen:
                stack.append((parent, False))

    grads = {loss: 1.0}
    for node in reversed(topo):
        g = grads.get(node)
        if g is None:
            continue
        node.grad = _accum(node.grad, g)
        for parent, vjp in node.parents:
            grads[parent] = _accum(grads.get(parent), vjp(g))
