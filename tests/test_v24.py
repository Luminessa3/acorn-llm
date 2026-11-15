"""
test_v24.py — 内置 Web UI + SSE 连接关闭 + 模型库/eco 端点
=============================================================
1. GET / 返回完整 UI(零外链 -> 离线可用)
2. GET /api/library 列出本地 .acorn
3. POST /api/eco 切换能效档位
4. SSE 响应带 Connection: close 且读完即结束(修: 之前永不关闭 ->
   读满整个响应的客户端会永久挂住)
"""
import io
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402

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
    import acorn as _a
    m = _a.load(os.path.join(D, "qwen.acorn"),
                 tokenizer_path=os.path.join(D, "tokenizer.json"),
                 kv_cache_kind="int8", ctx=256, eco="balanced")
    return m, D


def test_ui_html():
    from acorn.webui import UI_HTML
    html = UI_HTML
    assert "<!DOCTYPE html>" in html
    for need in ("/v1/chat/completions", "X-Acorn-Session", "/api/library",
                 "/api/eco", "image_url", "stream"):
        assert need in html, f"UI 缺少 {need}"
    # 零外链: 离线可用(本地产品的底线)
    # 注意: SVG 命名空间(http://www.w3.org/2000/svg)是 XML 标识, 不会被请求;
    # data: URI 也是内联的。真正要禁的是"会去网络上取资源"的 http(s) 引用。
    import re
    urls = re.findall(r'https?://[^\s"\'<>)]+', html)
    urls = [u for u in urls if "127.0.0.1" not in u and "localhost" not in u
            and "www.w3.org" not in u]
    assert not urls, f"UI 含外链: {urls[:3]}"
    ok("Web UI 完整 + 零外链", True, f"({len(html)} B)")


def test_endpoints():
    import http.client
    import json
    from http.server import ThreadingHTTPServer
    from acorn.server import _make_handler

    m, D = _model()
    if m is None:
        print("  [skip] 无 Qwen2.5-0.5B 模型")
        return
    handler = _make_handler(m, "t", "balanced", None, None, 256, D)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        # 1) UI
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("GET", "/")
        r = c.getresponse()
        body = r.read().decode("utf-8")
        c.close()
        assert r.status == 200 and "Acorn" in body
        assert "text/html" in r.getheader("Content-Type")
        ok("GET / 返回 Web UI", True, f"({len(body)} B)")

        # 2) 模型库
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("GET", "/api/library")
        r = c.getresponse()
        lib = json.loads(r.read().decode("utf-8"))
        c.close()
        assert r.status == 200 and "models" in lib
        ok("GET /api/library", True, f"({len(lib['models'])} 个模型)")

        # 3) eco 切换
        c = http.client.HTTPConnection("127.0.0.0" if False else "127.0.0.1",
                                      port, timeout=60)
        c.request("POST", "/api/eco",
                  body=json.dumps({"level": "turbo"}).encode(),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        eco = json.loads(r.read().decode("utf-8"))
        c.close()
        assert r.status == 200 and eco.get("ok")
        ok("POST /api/eco 切档", True, f"(threads={eco.get('threads')})")

        # 4) SSE: 读完即结束(不能挂住)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST", "/v1/chat/completions",
                  body=json.dumps({"model": "m", "messages": [
                      {"role": "user", "content": "说一句话"}],
                      "stream": True, "max_tokens": 8}).encode(),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert "text/event-stream" in r.getheader("Content-Type")
        conn = (r.getheader("Connection") or "").lower()
        raw = r.read().decode("utf-8")      # 关键: 必须能读完(不挂住)
        c.close()
        assert conn == "close", f"Connection 头应为 close, 实际 {conn!r}"
        assert "data: " in raw
        ok("SSE 读完即结束(Connection: close)", True, f"({len(raw)} B)")
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.24 Web UI 自测")
    test_ui_html()
    test_endpoints()
    print(f"\n全部通过 ({PASS} 项)")
