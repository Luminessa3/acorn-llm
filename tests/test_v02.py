"""
test_v02.py — v0.2 内核自测
============================
运行: python tests/test_v02.py

覆盖:
  1. RoPE: 正交性（范数保持）、逆变换往返、梯度数值对拍
  2. block_causal: n=1 全放行 / pos=0 退化为标准因果
  3. KV Cache 一致性: prefill+增量 decode 的 logits == 全前向最后行
  4. 流式生成: yield 拼接 == generate() 返回值
  5. top-p: 采样始终落在核集合内
  6. LoRA: 注入即零影响(B=0) / 训练只动适配器 / merge 前后等价
  7. 训练管线: 梯度裁剪+调度器下 loss 下降；LoRA 模式跑通
  8. 旧版 .acorn 兼容: 无 use_rope 键 -> False
  9. CLI: train -> run -> bench 冒烟
"""
import math
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import _autograd as ag  # noqa: E402
from acorn import _ops as ops  # noqa: E402
from acorn import lora  # noqa: E402
from acorn.model import TinyGPT, TinyGPTConfig  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def _small_cfg(vocab=9, rope=True):
    return TinyGPTConfig(vocab_size=vocab, d_model=8, n_layers=1, n_heads=2,
                         ctx=16, use_rope=rope)


# ----------------------------------------------------------------------

def test_rope_math():
    rng = random.Random(1)
    n, hd = 5, 8
    x = [[rng.uniform(-1, 1) for _ in range(hd)] for _ in range(n)]
    positions = [0, 1, 3, 7, 15]
    y = ops.rope_apply(x, positions, hd)
    # 正交性: 逐行范数不变
    for i in range(n):
        a = math.sqrt(sum(v * v for v in x[i]))
        b = math.sqrt(sum(v * v for v in y[i]))
        assert abs(a - b) < 1e-9, f"范数改变: {a} vs {b}"
    # 往返: forward 后 inverse 还原
    back = ops.rope_apply(y, positions, hd, inverse=True)
    worst = max(abs(back[i][j] - x[i][j]) for i in range(n) for j in range(hd))
    assert worst < 1e-9, f"往返误差 {worst}"
    ok("RoPE 正交性+往返", True, "(范数守恒, 逆变换还原 <1e-9)")


def test_rope_grad():
    rng = random.Random(2)
    m = TinyGPT(_small_cfg(), seed=2)
    idx, tg = [1, 3, 5, 2], [3, 5, 2, 7]

    def fwd():
        out = m.loss(idx, tg)
        return float(out.data if isinstance(out, ag.Node) else out)

    loss = m.loss(idx, tg)
    ag.backward(loss)
    h = 1e-6
    checked = 0
    for name in ["wq_0_0", "wk_0_1", "wv_0_0"]:
        node = m.params[name]
        data, grad = node.data, node.grad
        spots = [(i, j) for i in range(len(data)) for j in range(len(data[0]))]
        random.Random(3).shuffle(spots)
        for i, j in spots[:3]:
            orig = data[i][j]
            data[i][j] = orig + h
            lp = fwd()
            data[i][j] = orig - h
            lm = fwd()
            data[i][j] = orig
            num = (lp - lm) / (2 * h)
            ana = grad[i][j]
            assert abs(num - ana) / max(1.0, abs(num), abs(ana)) < 2e-3, \
                f"{name}[{i},{j}] {num:.6f} vs {ana:.6f}"
            checked += 1
    ok("RoPE 梯度对拍", True, f"({checked} 个位置)")


def test_block_causal():
    m1 = ops.block_causal(1, 5, 6)           # n=1: 全放行
    assert all(v == 0.0 for row in m1 for v in row)
    m0 = ops.block_causal(3, 0, 3)           # pos=0: 标准因果
    ref = [[0.0, -1e9, -1e9], [0.0, 0.0, -1e9], [0.0, 0.0, 0.0]]
    flat = [v for row in m0 for v in row]
    flat_ref = [v for row in ref for v in row]
    assert all(abs(a - b) < 1e-6 for a, b in zip(flat, flat_ref))
    # 增量: query 在 pos=2, m=3 -> 全放行（j<=2）
    mi = ops.block_causal(1, 2, 3)
    assert all(v == 0.0 for row in mi for v in row)
    ok("block_causal 掩码", True, "(n=1 放行 / pos=0 因果 / 增量放行)")


def test_kv_cache_consistency():
    for rope in (True, False):
        m = TinyGPT(_small_cfg(rope=rope), seed=4)
        p = {k: v.data for k, v in m.params.items()}
        ids = [1, 4, 2, 6, 3, 5]

        # 路径 A: 全前向最后一行 logits
        full = m.forward(ids, params=p)
        full = full.data if isinstance(full, ag.Node) else full
        ref = full[-1]

        # 路径 B: prefill 前 3 个 + 增量 3 个
        logits, cache = m.forward_infer(ids[:3])
        for nid in ids[3:]:
            logits, cache = m.forward_infer([nid], cache=cache)
        if ops.HAS_NUMPY:
            import numpy as _np
            diff = float(_np.max(_np.abs(_np.asarray(logits) - _np.asarray(ref))))
        else:
            diff = max(abs(a - b) for a, b in zip(logits, ref))
        assert diff < 1e-6, f"KV cache 不一致 (rope={rope}): max diff {diff}"
    ok("KV Cache 一致性", True, "(prefill+decode == 全前向, rope on/off, diff<1e-6)")


def test_stream_generate():
    model = acorn.train(steps=8, verbose=False)
    qm = acorn.AcornModel(model.config, {k: v.data for k, v in model.params.items()},
                          model.itos)
    a = qm.generate("Acorn: ", max_tokens=24, temperature=0.7, top_k=4, seed=5)
    b = "".join(qm.generate_stream("Acorn: ", max_tokens=24, temperature=0.7,
                                   top_k=4, seed=5))
    assert a == b, f"流式与非流式不一致:\n{a!r}\n{b!r}"
    ok("流式生成一致性", True, "(stream 拼接 == generate)")

    st = qm.last_stats
    assert st["decode_tokens"] == 24 and st["decode_tok_per_s"] > 0
    ok("生成统计 last_stats", True, f"(decode {st['decode_tok_per_s']:.0f} tok/s)")


def test_top_p():
    rng = random.Random(6)
    logits = [5.0, 4.0, 1.0, 0.5, 0.1, -1.0, -2.0, -3.0]
    # top_p=0.6: 大概率只落在前两个候选
    picks = set(ops.sample_topk(logits, 1.0, 8, rng, top_p=0.6) for _ in range(300))
    assert picks <= {0, 1}, f"top-p 越界: {picks}"
    ok("top-p 核采样", True, f"(300 次采样落在 {sorted(picks)})")


def test_lora():
    m = acorn.train(steps=6, verbose=False)
    # 1) 注入即零影响
    ids = [1, 3, 5, 2]
    before = m.forward(ids)
    before = before.data if isinstance(before, ag.Node) else before
    lora.inject_lora(m, rank=4)
    after = m.forward(ids)
    after = after.data if isinstance(after, ag.Node) else after
    if ops.HAS_NUMPY:
        import numpy as _np
        d0 = float(_np.max(_np.abs(_np.asarray(before) - _np.asarray(after))))
    else:
        d0 = max(abs(a - b) for ra, rb in zip(before, after) for a, b in zip(ra, rb))
    assert d0 < 1e-12, f"注入改变了前向 (diff {d0})"

    # 2) 训练只动适配器（基座字节不变）
    import copy
    frozen_snapshots = {name: copy.deepcopy(node.data)
                        for name, node in m.params.items()}
    lora.lora_parameters(m)  # smoke
    m2 = acorn.train(model=m, steps=4, verbose=False)  # LoRA 模式
    changed = [name for name, snap in frozen_snapshots.items()
               if ops.sq_sum(ops.sub(m2.params[name].data, snap)) > 1e-18]
    assert not changed, f"冻结参数被改动: {changed}"

    # 3) merge 等价：merge 后的普通前向 == adapter 前向
    with_adapter = m2.forward(ids)
    with_adapter = with_adapter.data if isinstance(with_adapter, ag.Node) else with_adapter
    lora.merge_lora(m2)
    merged = m2.forward(ids)
    merged = merged.data if isinstance(merged, ag.Node) else merged
    if ops.HAS_NUMPY:
        import numpy as _np
        dm = float(_np.max(_np.abs(_np.asarray(with_adapter) - _np.asarray(merged))))
    else:
        dm = max(abs(a - b) for ra, rb in zip(with_adapter, merged)
                 for a, b in zip(ra, rb))
    assert dm < 1e-9, f"merge 不等价 (diff {dm})"

    st = lora.stats(m2)
    assert st["adapters"] == 0  # merged
    ok("LoRA 全链路", True, "(注入零影响 / 基座字节冻结 / merge 等价 <1e-9)")


def test_train_pipeline():
    m = acorn.train(steps=15, verbose=False)
    seq = m.encode("The acorn framework ")
    out = m.loss(seq[:-1], seq[1:])
    l = float(out.data if isinstance(out, ag.Node) else out)
    assert l < math.log(m.config.vocab_size)
    # use_rope 默认开
    assert m.config.use_rope is True
    ok("训练管线(v0.2 调度+裁剪)", True, f"(loss {l:.3f} < ln(V), RoPE on)")


def test_old_pack_compat():
    cfg = TinyGPTConfig.from_dict({"vocab_size": 9, "d_model": 8, "n_layers": 1,
                                   "n_heads": 2, "ctx": 16})
    assert cfg.use_rope is False
    ok("旧 .acorn 兼容", True, "(无 use_rope 键 -> False)")


def test_cli():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    tmp = os.path.join(root, "cli_tmp.acorn")
    try:
        for args in (
            [sys.executable, "-m", "acorn", "train", "--steps", "8", "--out", tmp],
            [sys.executable, "-m", "acorn", "run", "--model", tmp,
             "--prompt", "Acorn: ", "--tokens", "12"],
            [sys.executable, "-m", "acorn", "bench", "--model", tmp, "--tokens", "12"],
        ):
            r = subprocess.run(args, cwd=root, env=env, capture_output=True,
                               text=True, timeout=300, encoding="utf-8",
                               errors="replace")
            assert r.returncode == 0, f"CLI 失败: {' '.join(args)}\n{r.stderr}"
        ok("CLI 冒烟 (train/run/bench)", True, "(python -m acorn ... 三个子命令)")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.2 自测 | 内核后端: "
          f"{'numpy' if ops.HAS_NUMPY else 'pure-python'}")
    test_rope_math()
    test_rope_grad()
    test_block_causal()
    test_kv_cache_consistency()
    test_stream_generate()
    test_top_p()
    test_lora()
    test_train_pipeline()
    test_old_pack_compat()
    test_cli()
    print(f"\n全部通过 ({PASS} 项)")
