"""
acorn.server — 本地 OpenAI 兼容 API 服务
========================================
像 Ollama 一样, 让任何 OpenAI 客户端指向本地 Acorn:

    POST /v1/chat/completions   对话（SSE 流式或一次性）
    POST /v1/completions       文本补全
    GET  /v1/models            模型列表
    GET  /health               健康检查
    POST /api/show              Acorn 扩展: 模型信息 (常驻内存/位宽/内核)

启动:
    acorn serve --model-dir ./models/Qwen2.5-0.5B --port 11434
    acorn serve --model-dir ... --gpu --eco turbo

客户端:
    from openai import OpenAI
    c = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="acorn")
    c.chat.completions.create(model="acorn", messages=[{"role":"user","content":"你好"}])
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

__all__ = ["serve", "main"]


def _model_display_name(path: str, siblings=None) -> str:
    """模型的展示名: 目录名(同目录多模型时补文件名)。

    "Qwen2.5-0.5B-Instruct" 或 "Qwen2.5-0.5B-Instruct · model-tuned"
    —— 训练产物与基座同名会让用户分不清哪个是刚训的。
    """
    import os
    rp = os.path.abspath(path)
    parent = os.path.basename(os.path.dirname(rp))
    fname = os.path.basename(rp)
    multi = False
    if siblings is None:
        try:
            multi = len([f for f in os.listdir(os.path.dirname(rp))
                         if f.endswith(".acorn")]) > 1
        except OSError:
            multi = False
    else:
        multi = len(siblings) > 1
    if parent and parent.lower() not in ("models", "model", "models_cache", ""):
        name = parent
    else:
        name = fname
    if multi:
        name = f"{name} · {fname[:-6]}"
    return name


def _scan_library(model_dir):
    """扫描本地 .acorn 文件(给 Web UI 的"模型库"面板用)。

    返回的每项: {name, file, path, size, mtime, is_tuned}
      - name: 展示名(同目录多个 .acorn 时带文件名, 否则训练产物与基座同名)
      - is_tuned: 文件名带 tuned/finetune/lora 等标记 -> 训练产物
    """
    import glob
    import os
    out = []
    seen = set()
    roots = []
    if model_dir:
        d = os.path.abspath(model_dir)
        roots += [d, os.path.dirname(d)]
    found = []
    for root in roots:
        for pat in (os.path.join(root, "*.acorn"),
                    os.path.join(root, "*", "*.acorn")):
            try:
                for p in glob.glob(pat):
                    rp = os.path.abspath(p)
                    if rp in seen:
                        continue
                    seen.add(rp)
                    found.append(rp)
            except OSError:
                pass
    for rp in found:
        fname = os.path.basename(rp)
        low = fname.lower()
        out.append({"name": _model_display_name(rp),
                    "file": fname, "path": rp,
                    "size": os.path.getsize(rp),
                    "mtime": os.path.getmtime(rp),
                    "is_tuned": any(k in low for k in
                                    ("tuned", "finetune", "fine_tune", "lora"))})
    out.sort(key=lambda x: -x["mtime"])
    return out


def _make_handler(model, model_name, eco=None, device=None, tokenizer=None,
                  ctx=0, model_dir=None, host_ref=None, slot=None):
    # slot: 可变模型槽(用于 Web UI 热切换模型); None 时用传入的 model
    if slot is None:
        slot = {"model": model, "name": model_name, "ctx": ctx,
                "tokenizer": tokenizer, "device": device}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        # ---------- 工具 ----------
        def log_message(self, fmt, *args):
            if os.environ.get("ACORN_VERBOSE"):
                super().log_message(fmt, *args)

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _sse_headers(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            # SSE 没有 Content-Length: 必须显式关闭连接, 否则读满整个响应的
            # 客户端(部分 OpenAI SDK 会 r.read() 到 EOF) 会永久挂住
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _read_json(self):
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n) if n else b"{}"
            return json.loads(raw.decode("utf-8"))

        def handle_one_request(self):
            # 客户端提前断开（浏览器刷新 / 超时）不该刷一屏 traceback
            try:
                super().handle_one_request()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        # ---------- 路由 ----------
        def do_GET(self):
            if self.path == "/" or self.path.startswith("/ui"):
                # 内置 Web 界面(零依赖/离线可用)
                from .webui import UI_HTML
                body = UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/api/library"):
                self._json({"models": _scan_library(model_dir),
                            "dir": model_dir})
                return
            if self.path.startswith("/v1/models"):
                self._json({
                    "object": "list",
                    "data": [{"id": slot["name"], "object": "model",
                              "created": int(time.time()),
                              "owned_by": "acorn",
                              "root": model_name,
                              "parent": None}],
                })
            elif self.path.startswith("/health"):
                self._json({"status": "ok", "model": slot["name"]})
            elif self.path.startswith("/api/show"):
                import acorn as _ac
                self._json({
                    "model": slot["name"],
                    "version": _ac.__version__,
                    "parameters": _model_num_params(slot["model"]),
                    "resident_bytes": _resident_bytes(slot["model"]),
                    "kernel": _kernel_info(),
                })
            else:
                self._json({"error": {"message": "not found"}}, 404)

        def do_POST(self):
            try:
                data = self._read_json()
            except Exception as e:
                self._json({"error": {"message": str(e)}}, 400)
                return
            try:
                if "/chat/completions" in self.path:
                    self._chat(data)
                elif "/completions" in self.path:
                    self._complete(data)
                elif "/api/eco" in self.path:
                    # Web UI: 切换能效档位
                    level = str(data.get("level", "balanced"))
                    try:
                        slot["model"].set_eco(level)
                        self._json({"ok": True, "level": level,
                                    "threads": getattr(slot["model"].eco, "threads", None)})
                    except Exception as e:
                        self._json({"error": {"message": str(e)}}, 400)
                elif "/api/load" in self.path:
                    # Web UI: 热切换模型(.acorn 路径)
                    path = str(data.get("path", ""))
                    try:
                        import acorn as _a
                        from .chat_cli import _find_model
                        if not path:
                            ap, tk, _ = _find_model(None, False)
                        else:
                            ap, tk = path, None
                            if os.path.exists(os.path.join(os.path.dirname(path),
                                                         "tokenizer.json")):
                                tk = os.path.join(os.path.dirname(path),
                                                  "tokenizer.json")
                        m2 = _a.load(ap, tokenizer_path=tk, kv_cache_kind="int8",
                                     ctx=slot.get("ctx") or 4096,
                                     eco=slot["model"].eco.level if slot["model"].eco else "balanced",
                                     device=slot.get("device"))
                        slot["model"] = m2
                        slot["name"] = _model_display_name(ap)
                        slot["tokenizer"] = tk
                        self._json({"ok": True, "model": slot["name"],
                                    "parameters": _model_num_params(m2),
                                    "resident_bytes": _resident_bytes(m2)})
                    except Exception as e:
                        self._json({"error": {"message": str(e)}}, 500)
                else:
                    self._json({"error": {"message": "not found"}}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass          # 客户端提前断开
            except Exception as e:
                # 兜底: 返回 500 + JSON 错误体，而不是直接断开连接
                # （否则 OpenAI 客户端只会看到 RemoteDisconnected，难以排查）
                if os.environ.get("ACORN_VERBOSE"):
                    import traceback
                    traceback.print_exc()
                try:
                    self._json({"error": {"message": f"{type(e).__name__}: {e}",
                                          "type": type(e).__name__}}, 500)
                except Exception:
                    pass

        # ---------- 端点 ----------
        def _chat(self, data):
            messages = data.get("messages", [])
            stream = bool(data.get("stream", False))
            temperature = float(data.get("temperature", 0.7))
            top_p = data.get("top_p")
            top_k = int(data.get("top_k", 40))
            max_tokens = int(data.get("max_tokens", 4096))
            repetition = float(data.get("repetition_penalty", 1.1))
            # 组装 prompt（ChatML / system + 历史）
            prompt, image_specs = _messages_to_prompt(messages, slot["model"])
            created = int(time.time())
            cid = f"chatcmpl-{created}-{os.getpid()}"
            sess_key = _session_key(self.headers, data)
            if not stream:
                text, stats = _generate(slot["model"], prompt, max_tokens, temperature,
                                       top_k, top_p, repetition, ctx,
                                       image_specs, sess_key)
                self._json({
                    "id": cid, "object": "chat.completion", "created": created,
                    "model": slot["name"],
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                                       "content": text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len(prompt),
                              "completion_tokens": stats.get("tokens", 0),
                              "total_tokens": len(prompt) + stats.get("tokens", 0)},
                    "acorn": stats,
                })
                return
            # ---- SSE 流式 ----
            self._sse_headers()
            t0 = time.time()
            n_tok = 0
            try:
                for chunk in _stream_generate(slot["model"], prompt, max_tokens,
                                             temperature, top_k, top_p,
                                             repetition, ctx, image_specs,
                                             sess_key):
                    n_tok += 1
                    self.wfile.write(
                        ("data: " + json.dumps({
                            "id": cid, "object": "chat.completion.chunk",
                            "created": created, "model": slot["name"],
                            "choices": [{"index": 0, "delta": {"content": chunk},
                                         "finish_reason": None}]},
                            ensure_ascii=False) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(
                    ("data: " + json.dumps({
                        "id": cid, "object": "chat.completion.chunk",
                        "created": created, "model": slot["name"],
                        "choices": [{"index": 0, "delta": {},
                                     "finish_reason": "stop"}],
                        "acorn": {"tokens": n_tok,
                                  "tok_per_s": n_tok / max(time.time() - t0, 1e-9)}},
                        ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _complete(self, data):
            prompt = data.get("prompt", "")
            stream = bool(data.get("stream", False))
            max_tokens = int(data.get("max_tokens", 4096))
            temperature = float(data.get("temperature", 0.7))
            created = int(time.time())
            cid = f"cmpl-{created}"
            sess_key = _session_key(self.headers, data)
            if not stream:
                text, stats = _generate(slot["model"], prompt, max_tokens, temperature,
                                       int(data.get("top_k", 40)),
                                       data.get("top_p"), 1.0, ctx,
                                       None, sess_key)
                self._json({
                    "id": cid, "object": "text_completion", "created": created,
                    "model": slot["name"],
                    "choices": [{"index": 0, "text": text,
                                 "finish_reason": "stop"}],
                    "usage": {"completion_tokens": stats.get("tokens", 0)},
                })
                return
            self._sse_headers()
            try:
                for chunk in _stream_generate(slot["model"], prompt, max_tokens,
                                             temperature, int(data.get("top_k", 40)),
                                             data.get("top_p"), 1.0, ctx,
                                             None, sess_key):
                    self.wfile.write(
                        ("data: " + json.dumps({
                            "id": cid, "object": "text_completion",
                            "created": created, "model": slot["name"],
                            "choices": [{"index": 0, "text": chunk,
                                         "finish_reason": None}]},
                            ensure_ascii=False) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def _messages_to_prompt(messages, model):
    """OpenAI messages -> Acorn prompt（按模型家族渲染）。

    之前这里对**所有**模型都拼 ChatML 风格, Llama3/Llama2 会完全跑偏;
    现在交给 chat.render_messages 按家族分别渲染(见 acorn/chat.py)。
    """
    from . import chat as _chat
    tok = getattr(model, "tokenizer", None)
    fam = _chat.detect_family(tok.special.keys() if tok else None)
    all_images = []
    norm = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role in ("system", "assistant"):
            norm.append({"role": role, "content": content})
            continue
        text, images = _split_content(content)
        all_images.extend(images)
        if images:
            # 多模态: 图像内容部分 -> 占位 token(真正的 embedding 由
            # MultimodalModel 注入; 文本部分照常拼接)
            tok_text = getattr(getattr(model, "mm", None),
                               "image_token_text", "<image>")
            for _ in images:
                text = tok_text + "\n" + text
        norm.append({"role": role, "content": text})
    return _chat.render_messages(norm, family=fam, tokenizer=tok), all_images

def _prepare_multimodal(model, image_specs):
    """载入图像到 mm 模型, 返回每张图占用的 token 数。"""
    mm = getattr(model, "mm", None)
    if not image_specs or mm is None:
        return []
    counts = []
    for spec in image_specs:
        n_tok = mm.set_image(_load_image_bytes(spec))
        counts.append(int(n_tok))
    return counts


def _split_content(content):
    """OpenAI content 可能是 str 或 [{type:text|image_url}, ...]。

    返回 (text, images) —— images 为 [{'bytes':...}] 或 [{'url':...}]。
    """
    if isinstance(content, str):
        return content, []
    text_parts = []
    images = []
    for part in (content or []):
        if not isinstance(part, dict):
            text_parts.append(str(part))
            continue
        if part.get("type") == "text":
            text_parts.append(part.get("text", ""))
        elif part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            images.append({"url": url})
    return "\n".join(text_parts), images


def _load_image_bytes(spec):
    """取图像字节: data URI(base64) 或 http(s) URL。"""
    import base64
    url = spec.get("url", "") if isinstance(spec, dict) else str(spec)
    if url.startswith("data:"):
        b64 = url.split(",", 1)[1]
        return base64.b64decode(b64)
    if url.startswith("http://") or url.startswith("https://"):
        import urllib.request
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read()
    raise ValueError(f"不支持的图像来源: {url[:40]}")


def _generate(model, prompt, max_tokens, temperature, top_k, top_p, repetition,
              ctx=0, image_specs=None, session_key=None):
    """一次性生成（复用 ChatSession 的采样/惩罚/停止序列逻辑）。"""
    from .session import ChatSession
    from .chat import sample_with_penalties, Stopper, chat_stop_ids
    sess = ChatSession(model)
    full_ids, ids, cache, reused = _prepare_prefix(model, prompt, session_key,
                                                  image_specs)
    stopper = Stopper(chat_stop_ids(sess.tok, sess.fam), tokenizer=sess.tok)
    out = []
    out = []
    if ctx:
        room = ctx - len(ids) - 1
        if room < max_tokens:
            max_tokens = max(1, room)
    mm = getattr(model, "mm", None)
    counts = _prepare_multimodal(model, image_specs)
    if counts and mm is not None:
        ids = mm.expand_placeholders(ids, mm.image_token_id, counts)
        lg, cache = mm.forward(ids)
    elif cache is not None:
        lg, cache = model._llama.forward(ids, cache=cache)
    else:
        lg, cache = model._llama.forward(ids)
    while len(out) < max_tokens:
        nid = sample_with_penalties(lg, out + full_ids[-64:], temperature, top_k,
                                    top_p, repetition)
        out.append(nid)
        if stopper.check(nid):
            break
        lg, cache = model._llama.forward([nid], cache)
    text = ""
    if sess.tok:
        # 多字节字符常被劈到两个 token 里: 必须用增量解码器(流式路径同款),
        # 否则非流式响应会出现 "?" 乱码
        from .tokenizer import ByteStreamDecoder
        # passthrough: <think>/<think> 必须以文本透传, 否则被静默丢掉 ->
        # Web UI 无法区分思考和正文(Qwen3 的思考链会混在回答里)
        sd = ByteStreamDecoder(sess.tok, passthrough=("<think>", "</think>"))
        text = sd.feed(out) + sd.flush()
    if session_key and not image_specs:
        # 存回会话: 下一轮同前缀可复用 KV
        _session_put(session_key, full_ids + out, cache)
    return text, {"tokens": len(out), "reused_tokens": reused}


def _stream_generate(model, prompt, max_tokens, temperature, top_k, top_p,
                     repetition, ctx=0, image_specs=None, session_key=None):
    from .session import ChatSession
    from .chat import sample_with_penalties, Stopper, chat_stop_ids
    from .tokenizer import ByteStreamDecoder
    sess = ChatSession(model)
    full_ids, ids, cache, reused = _prepare_prefix(model, prompt, session_key,
                                                  image_specs)
    sd = ByteStreamDecoder(sess.tok, passthrough=("<think>", "</think>"))
    stopper = Stopper(chat_stop_ids(sess.tok, sess.fam), tokenizer=sess.tok)
    if ctx:
        room = ctx - len(ids) - 1
        if room < max_tokens:
            max_tokens = max(1, room)
    mm = getattr(model, "mm", None)
    counts = _prepare_multimodal(model, image_specs)
    if counts and mm is not None:
        ids = mm.expand_placeholders(ids, mm.image_token_id, counts)
        lg, cache = mm.forward(ids)
    elif cache is not None:
        lg, cache = model._llama.forward(ids, cache=cache)
    else:
        lg, cache = model._llama.forward(ids)
    out = []
    while len(out) < max_tokens:
        nid = sample_with_penalties(lg, out + full_ids[-64:], temperature, top_k,
                                    top_p, repetition)
        out.append(nid)
        yield sd.feed([nid])
        if stopper.check(nid):
            break
        lg, cache = model._llama.forward([nid], cache)

    if session_key and not image_specs:
        _session_put(session_key, full_ids + out, cache)


def _model_num_params(model):
    try:
        return model.num_params()
    except Exception:
        return None


def _resident_bytes(model):
    try:
        return model.resident_bytes()
    except Exception:
        return None


# ==========================================================================
# 会话级 KV 复用（多轮对话不重算历史）
# ==========================================================================
# ollama/llama.cpp 都有"prompt cache": 下一轮的 prompt 与上一轮共享前缀,
# 于是只前向新增部分。本实现按 token 前缀匹配, 复用上一轮的 KV cache。
_SESSIONS = {}                 # key -> {"ids": [...], "cache": {...}, "t": ts}
_SESSIONS_MAX = 4              # 最多保留几个会话(每个占一份 KV 内存)
_SESSION_LOCK = threading.Lock()


def _session_key(headers, data):
    """会话标识: 显式 header > body.user > 默认单会话。"""
    key = None
    try:
        key = headers.get("x-acorn-session")
    except Exception:
        pass
    if not key and isinstance(data, dict):
        key = data.get("user") or data.get("session_id")
    return key or "default"


def _session_get(key):
    with _SESSION_LOCK:
        st = _SESSIONS.get(key)
        if st is not None:
            st["t"] = time.time()
        return st


def _session_put(key, ids, cache):
    if not key or cache is None:
        return
    with _SESSION_LOCK:
        _SESSIONS[key] = {"ids": list(ids), "cache": cache, "t": time.time()}
        while len(_SESSIONS) > _SESSIONS_MAX:      # LRU 淘汰
            oldest = min(_SESSIONS.items(), key=lambda kv: kv[1]["t"])[0]
            _SESSIONS.pop(oldest, None)


def _session_drop(key):
    with _SESSION_LOCK:
        _SESSIONS.pop(key, None)


def _prepare_prefix(model, prompt, session_key, image_specs=None):
    """编码 prompt 并尽可能复用会话 KV。

    返回 (full_ids, ids, cache, reused_tokens):
      - full_ids: 完整 prompt 的 token 序列(存回会话用)
      - ids: 只含"需要新算的部分"(cache 已含前缀)
      - cache: None -> 全量前向
    """
    from .session import ChatSession
    sess = ChatSession(model)
    full = list(sess.tok.encode(prompt, allow_special=True)) if sess.tok else []
    if image_specs:
        return full, full, None, 0       # 多模态: 图像 embedding 与位置绑定, 不复用
    st = _session_get(session_key) if session_key else None
    if st and st.get("ids"):
        old = st["ids"]
        n = 0
        lim = min(len(old), len(full))
        while n < lim and old[n] == full[n]:
            n += 1
        c = st.get("cache")
        # 阈值 4: 复用任何有意义的公共前缀(省下的 prefill 远比判定成本高)
        if c is not None and n >= 4 and c.get("len", 0) >= n:
            c["len"] = n                   # 回退 KV 指针到公共前缀
            if n >= len(full):
                # 整个 prompt 都在缓存里 -> 重算最后 1 个位置以拿到 logits
                c["len"] = max(0, len(full) - 1)
                return full, full[-1:], c, n
            return full, full[n:], c, n
    return full, full, None, 0


def _kernel_info():
    try:
        from ._kernels import info
        return info()
    except Exception:
        return {}


def _pick_port(host, port, tries=10):
    """端口被占则自动顺延(Ollama 默认占 11434, 我们默认 11435)。"""
    import socket
    for i in range(tries):
        p = port + i
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, p))
            return p
        except OSError:
            pass
        finally:
            s.close()
    return port


def serve(model_dir=None, host="127.0.0.1", port=11435, eco="whisper",
          gpu=False, ctx=4096, model_name=None, auto_convert=False):
    """启动本地 API 服务（阻塞）。"""
    import acorn
    from .chat_cli import _find_model

    acorn_path, tok_path, _ = _find_model(model_dir, auto_convert)
    name = model_name or os.path.basename(os.path.dirname(acorn_path))
    print(f"[acorn] 加载模型 {name} ...")
    model = acorn.load(acorn_path, tokenizer_path=tok_path, kv_cache_kind="int8",
                       ctx=ctx, eco=eco, device="cuda" if gpu else None)
    handler = _make_handler(model, name, eco, "cuda" if gpu else None, None, ctx,
                            os.path.dirname(os.path.abspath(acorn_path)))
    # 模型库里有多个模型时提示怎么换(命令行 --model-name / 网页右侧模型库)
    try:
        lib = _scan_library(os.path.dirname(os.path.abspath(acorn_path)))
        if len(lib) > 1:
            print(f"         模型库里有 {len(lib)} 个模型, 可随时在网页右侧切换:")
            for it in lib[:6]:
                tag = " [微调]" if it.get("is_tuned") else ""
                print(f"           - {it['name']}{tag}  ({it['size']/1048576:.0f} MB)")
    except Exception:
        pass
    port = _pick_port(host, port)
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    print(f"[acorn] API 就绪: http://{host}:{port}/v1  (模型 {name})")
    print(f"         Web UI: http://{host}:{port}/")
    print(f"         acorn 版本: {__import__('acorn').__version__}")
    try:
        from .license import check_license
        lic = check_license()
        tag = "永久" if lic.get("permanent") else lic.get("status")
        print(f"         授权: {tag} — {lic.get('message', '')}")
    except Exception:
        pass  # 授权模块异常不阻塞服务
    print("         OpenAI 客户端: base_url=f'http://%s:%d/v1', api_key='acorn'" % (host, port))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[acorn] 服务已停止")
    finally:
        httpd.server_close()
    return 0


def main(argv=None) -> int:
    import argparse
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="acorn serve",
                                 description="Acorn 本地 OpenAI 兼容 API")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11435,
                   help="监听端口(默认 11435; 被占用会自动顺延)")
    ap.add_argument("--eco", default="whisper",
                    choices=["whisper", "balanced", "turbo"])
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--auto-convert", action="store_true")
    args = ap.parse_args(argv)
    return serve(args.model_dir, args.host, args.port, args.eco, args.gpu,
                 args.ctx, args.model_name, args.auto_convert)

