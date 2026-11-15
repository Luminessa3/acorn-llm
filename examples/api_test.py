"""本地 OpenAI 兼容 API 端到端测试（纯 http.client，无需 openai 库）

用法：
    1) 另开终端起服务：
       python -m acorn serve --model-dir models/Qwen2.5-0.5B --port 11434
    2) 跑测试：
       python examples/api_test.py [端口]
"""
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import http.client

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 11434


def req(path, method="GET", body=None, timeout=300):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    hdrs = {"Content-Type": "application/json"}
    c.request(method, path, body=json.dumps(body).encode() if body else None,
              headers=hdrs)
    r = c.getresponse()
    data = r.read().decode("utf-8")
    c.close()
    return r.status, data


# 等待服务起来
for _ in range(60):
    try:
        s, _ = req("/health")
        if s == 200:
            break
    except Exception:
        time.sleep(1)
else:
    print("服务未就绪")
    sys.exit(1)

print("=== 1) GET /v1/models ===")
s, d = req("/v1/models")
print("  status", s, "|", json.loads(d)["data"][0]["id"])

print("\n=== 2) POST /v1/chat/completions (非流式) ===")
t0 = time.time()
s, d = req("/v1/chat/completions", "POST", {
    "model": "acorn",
    "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
    "max_tokens": 60, "temperature": 0.7,
})
obj = json.loads(d)
print("  status", s)
print("  content:", repr(obj["choices"][0]["message"]["content"][:120]))
print("  usage:", obj["usage"], "| acorn:", obj.get("acorn"))

print("\n=== 3) POST /v1/chat/completions (SSE 流式) ===")
c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
c.request("POST", "/v1/chat/completions",
          body=json.dumps({
              "model": "acorn",
              "messages": [{"role": "user", "content": "1+1=?"}],
              "max_tokens": 30, "stream": True, "temperature": 0.0,
          }).encode(),
          headers={"Content-Type": "application/json"})
r = c.getresponse()
print("  content-type:", r.getheader("Content-Type"))
chunks, done = [], False
t0 = time.time()
while True:
    line = r.readline()
    if not line:
        break
    line = line.decode("utf-8").strip()
    if line.startswith("data: "):
        payload = line[6:]
        if payload == "[DONE]":
            done = True
            break
        o = json.loads(payload)
        chunks.append(o["choices"][0]["delta"].get("content", ""))
c.close()
text = "".join(chunks)
print(f"  收到 {len(chunks)} 个 chunk | DONE={done} | {time.time()-t0:.1f}s")
print("  拼接结果:", repr(text[:100]))

print("\n=== 4) GET /api/show (Acorn 扩展) ===")
s, d = req("/api/show")
o = json.loads(d)
print("  参数:", o["parameters"], "| 常驻:", round(o["resident_bytes"] / 1e6, 1), "MB")
print("  内核:", {k: o["kernel"][k] for k in ("native", "avx2", "threads")})

print("\n=== 5) POST /v1/completions (文本补全) ===")
s, d = req("/v1/completions", "POST", {
    "model": "acorn", "prompt": "The capital of France is",
    "max_tokens": 20, "temperature": 0.0})
print("  status", s, "|", repr(json.loads(d)["choices"][0]["text"][:80]))

print("\n全部 API 测试通过")
