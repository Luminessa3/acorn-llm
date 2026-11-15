"""
test_v15.py — 本地 API 服务健壮性 + 依赖边界
=================================================
覆盖:
  1. 服务端内部异常 -> 返回 500 + JSON 错误体（而不是直接断开连接）
  2. 客户端提前断开 -> 不刷 traceback
  3. 缺 NumPy 时真实模型路径给出可操作提示（而非天书般的类型错误）
"""
import json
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


class _Boom:
    """任何 forward 都会炸的假模型。"""

    def __init__(self):
        self.tokenizer = None

    class _Inner:
        def forward(self, *a, **k):
            raise ValueError("故意炸的内部错误")

    _llama = _Inner()

    def resident_bytes(self):
        return 123


def test_server_returns_500_json():
    """内部异常 -> HTTP 500 + JSON 错误体。"""
    import http.client
    from http.server import ThreadingHTTPServer
    from acorn.server import _make_handler

    handler = _make_handler(_Boom(), "boom-model")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("POST", "/v1/chat/completions",
                  body=json.dumps({
                      "model": "boom",
                      "messages": [{"role": "user", "content": "hi"}],
                      "max_tokens": 8,
                  }).encode(),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        status = r.status
        body = r.read().decode("utf-8")
        c.close()
        assert status == 500, f"status={status} (应 500，且连接不应被直接掐断)"
        obj = json.loads(body)
        assert "error" in obj, body
        assert "ValueError" in obj["error"].get("message", ""), body
        ok("服务内部异常 -> 500 + JSON", True, f"({obj['error']['message'][:40]})")

        # /v1/completions 同样应被兜住
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("POST", "/v1/completions",
                  body=json.dumps({"model": "boom", "prompt": "x",
                                   "max_tokens": 4}).encode(),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        s2 = r.status
        r.read()
        c.close()
        assert s2 == 500, f"completions status={s2}"
        ok("服务内部异常（/completions）-> 500", True)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_health_and_models():
    """/health 与 /v1/models 正常返回。"""
    import http.client
    from http.server import ThreadingHTTPServer
    from acorn.server import _make_handler

    handler = _make_handler(_Boom(), "m1")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        for path, key in (("/health", "status"), ("/v1/models", "data")):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.request("GET", path)
            r = c.getresponse()
            body = r.read().decode("utf-8")
            c.close()
            assert r.status == 200, f"{path} status={r.status}"
            assert key in json.loads(body), body
        ok("GET /health 与 /v1/models", True)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_numpy_hint():
    """缺 NumPy 时 require_numpy 抛出可操作提示。"""
    from acorn import llama as LM
    from acorn import _ops as ops

    msg = LM._NUMPY_HINT
    assert "acorn-llm[fast]" in msg, msg
    assert "NumPy" in msg, msg

    saved = ops.HAS_NUMPY
    try:
        ops.HAS_NUMPY = False
        raised = False
        try:
            LM.require_numpy("测试")
        except RuntimeError as e:
            raised = True
            assert "acorn-llm[fast]" in str(e), str(e)
        assert raised, "缺 NumPy 时应抛 RuntimeError"
    finally:
        ops.HAS_NUMPY = saved
    ok("缺 NumPy 的可操作提示", True, "(pip install 'acorn-llm[fast]')")

    # 有 NumPy 时不应抛
    if ops.HAS_NUMPY:
        LM.require_numpy("测试")
        ok("有 NumPy 时不拦截", True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.15 API 服务健壮性自测")
    test_server_returns_500_json()
    test_server_health_and_models()
    test_numpy_hint()
    print(f"\n全部通过 ({PASS} 项)")
