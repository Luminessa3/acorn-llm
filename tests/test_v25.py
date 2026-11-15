"""Web UI v2 验收: 视觉元素 / 新端点 / 无外链"""
import io
import json
import os
import sys
import threading

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\3ai-llm\s3mNTCPGN")

import acorn  # noqa: E402
from acorn.webui import UI_HTML  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_ui_features():
    h = UI_HTML
    for feat, needle in (
            ("会话侧栏", "convList"), ("停止生成", "AbortController"),
            ("复制按钮", "navigator.clipboard"), ("重发", "regen"),
            ("主题切换", "acorn.theme"), ("模型热切换", "/api/load"),
            ("设置弹层", "acorn.sys"), ("系统提示词", "role:'system'"),
            ("移动端适配", "@media(max-width:760px)"),
            ("图片粘贴", "clipboardData"), ("拖拽", "drop"),
            ("明暗主题", "data-theme"), ("tok/s 统计", "tok/s"),
            ("pre 代码块", "<pre>"), ("引用块", "blockquote")):
        assert needle in h, f"UI 缺少 {feat} ({needle})"
    import re
    urls = [u for u in re.findall(r'https?://[^\s"\'<>)]+', h)
            if "127.0.0.1" not in u and "localhost" not in u
            and "www.w3.org" not in u]        # SVG 命名空间不是网络请求
    assert not urls, f"含外链: {urls[:3]}"
    ok("Web UI v2 功能齐备 + 零外链", True, f"({len(h)} B)")


def test_load_endpoint():
    import http.client
    from http.server import ThreadingHTTPServer
    from acorn.server import _make_handler

    D = r"D:\3ai-llm\s3mNTCPGN\models\Qwen2.5-0.5B"
    if not os.path.exists(os.path.join(D, "qwen.acorn")):
        print("  [skip] 无模型")
        return
    m = acorn.load(os.path.join(D, "qwen.acorn"),
                   tokenizer_path=os.path.join(D, "tokenizer.json"),
                   kv_cache_kind="int8", ctx=256, eco="balanced")
    slot = {"model": m, "name": "Qwen2.5-0.5B", "ctx": 256,
            "tokenizer": os.path.join(D, "tokenizer.json"), "device": None}
    handler = _make_handler(m, "Qwen2.5-0.5B", "balanced", None, None, 256, D,
                            slot=slot)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("GET", "/api/show")
        r = c.getresponse()
        j = json.loads(r.read().decode())
        c.close()
        assert r.status == 200 and j.get("model")
        ok("GET /api/show 走 slot", True, f"(model={j['model']})")

        c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        c.request("POST", "/api/load",
                  body=json.dumps({"path": os.path.join(D, "qwen.acorn")}).encode(),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        j = json.loads(r.read().decode())
        c.close()
        assert r.status == 200 and j.get("ok"), j
        ok("POST /api/load 热切换模型", True, f"(-> {j['model']})")
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.25 Web UI v2 自测")
    test_ui_features()
    test_load_endpoint()
    print(f"\n全部通过 ({PASS} 项)")
