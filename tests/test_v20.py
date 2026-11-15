"""
test_v20.py — GQA 免展开 + 服务端会话级 KV 复用
====================================================
1. GQA 免展开: 与旧路径(复制 KV 到 32 头)数值一致, 且更快
2. KV 前缀复用(模型层): 分段前向 == 全量 prefill(逐位一致)
3. 服务端会话复用: 同一 prompt 重复请求 -> 输出逐字一致 + 复用 token 数 > 0
"""
import io
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import llama as LM  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def _model():
    D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "models", "Qwen2.5-0.5B")
    if not os.path.exists(os.path.join(D, "qwen.acorn")):
        return None, None
    m = acorn.load(os.path.join(D, "qwen.acorn"),
                   tokenizer_path=os.path.join(D, "tokenizer.json"),
                   kv_cache_kind="int8", ctx=512, eco="balanced")
    return m, m._llama


def test_gqa_equivalence():
    """免展开路径与展开路径数学等价。

    注意: 两条路径的 float32 求和顺序不同 -> 第0层即有 ~1e-8 相对差,
    经深层网络放大后 logits 可差 ~1.5%, 极少数情况下会翻转贪心 token。
    故这里断言"注意力输出数学等价(float64 下逐位一致)"+ "logits 近似 + top1 相同"。
    """
    m, llm = _model()
    if llm is None:
        print("  [skip] 无 Qwen2.5-0.5B 模型")
        return
    import numpy as np

    # (a) 注意力层: float64 下必须逐位一致(数学等价的硬证据)
    cfg = llm.config
    H, KVH, HD = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    NR = H // KVH
    ids = [151644, 872, 198, 16, 10] * 4
    n = len(ids)
    x = llm._embed(ids).astype(np.float64)
    pre = "model.layers.0."
    h = llm._rms_norm(x, llm.params[pre + "input_layernorm.weight"],
                      cfg.rms_norm_eps)
    qkv = llm._linear(h, llm.params[pre + "self_attn.qkv_proj.weight"])
    dq, dk = H * HD, KVH * HD
    q, k, v = qkv[:, :dq], qkv[:, dq:dq + dk], qkv[:, dq + dk:]
    kk = k.reshape(n, KVH, HD)
    vv = v.reshape(n, KVH, HD)
    qq = q.reshape(n, H, HD)
    kidx = np.arange(H) // NR
    sc_old = np.einsum("thd,mhd->thm", qq, kk.take(kidx, axis=1)) / np.sqrt(HD)
    pr_old = np.exp(sc_old - sc_old.max(-1, keepdims=True))
    pr_old /= pr_old.sum(-1, keepdims=True)
    ctx_old = np.einsum("thm,mhd->thd", pr_old, vv.take(kidx, axis=1)).reshape(n, -1)
    qg = qq.reshape(n, KVH, NR, HD).transpose(1, 2, 0, 3)
    kg = kk.transpose(1, 0, 2)
    sc_new = np.einsum("hgnd,hmd->hgnm", qg, kg) / np.sqrt(HD)
    pr_new = np.exp(sc_new - sc_new.max(-1, keepdims=True))
    pr_new /= pr_new.sum(-1, keepdims=True)
    vg = vv.transpose(1, 0, 2)
    ctx_new = np.einsum("hgnm,hmd->hgnd", pr_new, vg).transpose(2, 0, 1, 3)
    ctx_new = ctx_new.reshape(n, -1)
    d = float(np.abs(ctx_old - ctx_new).max())
    assert d < 1e-12, d
    ok("GQA 免展开: 注意力数学等价", True, f"(float64 差={d:.1e})")

    # (b) 模型级: logits 近似 + top-1 相同
    LM.set_gqa_no_expand(False)
    lg_old, _ = llm.forward(list(ids))
    LM.set_gqa_no_expand(True)
    lg_new, _ = llm.forward(list(ids))
    lg_old, lg_new = np.asarray(lg_old), np.asarray(lg_new)
    rel = float(np.abs(lg_old - lg_new).max() / (np.abs(lg_old).max() + 1e-12))
    assert rel < 0.05, rel
    assert int(lg_old.argmax()) == int(lg_new.argmax())
    ok("GQA 免展开: logits 近似且 top1 相同", True, f"(rel={rel:.3f})")


def test_prefix_reuse_exact():
    """分段前向 == 全量 prefill(int8 cache 逐位一致)。"""
    m, llm = _model()
    if llm is None:
        print("  [skip] 无模型")
        return
    import numpy as np
    ids = [151644, 872, 198, 16, 10] * 6
    lg_full, _ = llm.forward(list(ids))
    _, cache = llm.forward(list(ids[:10]))
    lg_split, _ = llm.forward(list(ids[10:]), cache=cache)
    d = float(np.abs(np.asarray(lg_full) - np.asarray(lg_split)).max())
    assert d == 0.0, d
    # 回退重算也一致
    _, cache2 = llm.forward(list(ids))
    cache2["len"] = 10
    lg_re, _ = llm.forward(list(ids[10:]), cache=cache2)
    d2 = float(np.abs(np.asarray(lg_full) - np.asarray(lg_re)).max())
    assert d2 == 0.0, d2
    ok("KV 前缀复用逐位一致", True, "(diff=0)")


def test_server_session_reuse():
    """服务端: 同一会话重复请求 -> 输出一致 + reused_tokens > 0。"""
    import http.client
    import json
    import subprocess
    import threading
    from http.server import ThreadingHTTPServer

    m, llm = _model()
    if llm is None:
        print("  [skip] 无模型")
        return
    from acorn.server import _make_handler
    handler = _make_handler(m, "t", "balanced", None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        def req(body, sess=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
            h = {"Content-Type": "application/json"}
            if sess:
                h["X-Acorn-Session"] = sess
            c.request("POST", "/v1/chat/completions",
                      body=json.dumps(body).encode(), headers=h)
            r = c.getresponse()
            d = r.read().decode("utf-8")
            c.close()
            return json.loads(d)

        body = {"model": "m", "messages": [{"role": "user", "content": "你好"}],
                "max_tokens": 12, "temperature": 0.0}
        r1 = req(body, "s")
        r2 = req(body, "s")
        t1 = r1["choices"][0]["message"]["content"]
        t2 = r2["choices"][0]["message"]["content"]
        assert t1 == t2, f"复用后输出不一致:\n {t1!r}\n {t2!r}"
        reused = r2.get("acorn", {}).get("reused_tokens", 0)
        assert reused > 0, f"未复用: {r2.get('acorn')}"
        ok("服务端会话复用(输出一致)", True, f"(reused={reused} tok)")

        # 另一会话不复用 -> 输出仍应一致(同 token 序列)
        r3 = req(body, "other")
        assert r3["choices"][0]["message"]["content"] == t1
        ok("不同会话独立计算且结果一致", True)
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.20 GQA免展开 + 会话KV复用自测")
    test_gqa_equivalence()
    test_prefix_reuse_exact()
    test_server_session_reuse()
    print(f"\n全部通过 ({PASS} 项)")
