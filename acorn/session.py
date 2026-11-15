"""
acorn.chat.ChatSession — 多轮对话会话
======================================
跨轮 KV Cache 复用: 每轮只前向【增量】(上轮结尾 + 新用户输入),
历史不重算 —— 多轮对话的 prefill 成本从 O(历史²) 降到 O(增量)。

状态:
  ids    : 完整对话 token 序列（模板含头）
  cache  : KV 缓存（len 与 ids 对齐）
"""
from __future__ import annotations

import random

from . import chat as _chat
from .tokenizer import ByteStreamDecoder


class ChatSession:
    def __init__(self, model, system: str = None, seed: int = None,
                 ctx_limit: int = None):
        self.m = model                      # LlamaAcornModel
        self.tok = model.tokenizer
        self.ctx_limit = ctx_limit          # 上下文上限(用于钳制回答长度)
        self.mm = getattr(model, "mm", None)   # 多模态(可选)
        self._image_paths = []              # 待注入的图像路径
        self.fam = _chat.detect_family(
            self.tok.special.keys() if self.tok else None)
        self.rng = random.Random(seed if seed is not None else 0x4C0FFEE)
        # 官方 jinja 模板优先(v0.11.19): 各家格式只有官方模板是对的
        self.tpl = _chat.get_chat_template(self.tok)
        self.sys_text = system
        if self.tpl:
            # 固定前缀(system 块)只出现一次; 后续每轮只追加"用户块+assistant开头"
            self.head_text = _chat.template_head(self.tpl, self.tok, system)
        else:
            sys_part = (f"system\n{system}\n"
                        if (system and self.fam == "chatml") else "")
            head = {"chatml": sys_part + "user\n",
                    "gemma": _chat.bos_prefix(self.tok)}.get(self.fam, "")
            self.head_text = head
        self.ids = self.tok.encode(self.head_text, allow_special=True) \
            if self.head_text else []
        # Qwen3 类模型: 词表含 <think> -> 模板注入开标签, 强制走带标签思考流
        # (UI 才能区分 [thinking] 与正式回答)
        self.thinking = bool(self.tok and (
            "<think>" in getattr(self.tok, "special", {})
            or "<think>" in getattr(self.tok, "vocab", {})))
        # 词表含 </think> -> 流里一定能精确切(解码器透传), TUI 关掉空行启发式
        self.has_close_tag = bool(self.tok and (
            "</think>" in getattr(self.tok, "special", {})
            or "</think>" in getattr(self.tok, "vocab", {})))
        self.cache = None
        self.turns = 0
        self.last_stats = None

    # ------------------------------------------------------------------

    def _forward(self, ids, cache=None):
        """统一前向入口: 有多模态时走 mm(注入图像 embedding)。"""
        if self.mm is not None:
            return self.mm.forward(ids, cache=cache)
        return self.m._llama.forward(ids, cache=cache)

    def add_image(self, path_or_bytes):
        """排队一张图像(下一轮随文本一起送入模型)。"""
        if self.mm is None:
            raise RuntimeError("当前模型没有多模态旁挂文件(.mm)")
        self._image_paths.append(path_or_bytes)
        return len(self._image_paths)

    def _user_turn_text(self, text: str) -> str:
        """构造 [上一轮结尾 + 新用户块]，返回增量文本。"""
        th = "<think>\n" if self.thinking else ""
        if self.tpl:
            # 官方模板: 渲染 [system, user] 再去掉固定前缀(head)
            msgs = []
            if self.sys_text:
                msgs.append({"role": "system", "content": self.sys_text})
            msgs.append({"role": "user", "content": text})
            try:
                full = _chat.render_template(self.tpl, msgs, self.tok)
                if self.head_text and full.startswith(self.head_text):
                    return full[len(self.head_text):] + th
                return full + th
            except Exception:
                pass
        if self.fam == "chatml":
            if self.turns == 0:
                return f"{text}<|im_end|>\n<|im_start|>assistant\n{th}"
            return (f"<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
                    f"<|im_start|>assistant\n{th}")
        if self.fam == "gemma":
            # Gemma 官方格式(每轮独立闭合):
            #   <start_of_turn>user\n…<end_of_turn>\n<start_of_turn>model\n
            return (f"<start_of_turn>user\n{text}<end_of_turn>\n"
                    f"<start_of_turn>model\n")
        return f"\nUser: {text}\nAssistant:"

    def _snapshot(self):
        """生成前的状态快照（Ctrl+C 中断后回滚用）。"""
        return (len(self.ids),
                self.cache["len"] if self.cache is not None else None,
                len(self.cache["hist"]) if (
                    self.cache is not None and "hist" in self.cache) else None)

    def _rollback(self, snap):
        """回滚到快照: KV 数组是预分配+位置写, 只需把 len 指回去。"""
        n_ids, n_cache, n_hist = snap
        del self.ids[n_ids:]
        if self.cache is not None:
            if n_cache is not None:
                self.cache["len"] = n_cache
            if n_hist is not None:
                del self.cache["hist"][n_hist:]

    def send(self, text: str, max_tokens: int = 200, temperature: float = 0.7,
             top_k: int = 40, top_p: float = None, repetition: float = 1.1,
             stream=True, speculative=False, max_draft: int = 4):
        """一轮对话。stream=True 时逐 token yield 文本片段, 结束返回 (text, stats)。"""
        import numpy as np
        from .chat import sample_with_penalties, Stopper, chat_stop_ids

        delta = self._user_turn_text(text)
        # 多模态: 图像占位 token 放在用户内容前, 并展开成 N 个位置
        img_counts = []
        if self.mm is not None and self._image_paths:
            tok_text = getattr(self.mm, "image_token_text", "<image>")
            delta = delta.replace(f"<|im_start|>user\n",
                                  f"<|im_start|>user\n{tok_text}\n", 1)
            for path in self._image_paths:
                n_tok = self.mm.set_image(path)
                img_counts.append(int(n_tok))
            self._image_paths = []
        delta_ids = self.tok.encode(delta, allow_special=True)
        if img_counts and self.mm is not None:
            delta_ids = self.mm.expand_placeholders(
                delta_ids, self.mm.image_token_id, img_counts)
        snap = self._snapshot()          # 本轮 prefill 之前(回滚=废弃整轮)
        out_ids = []
        completed = False
        # 上下文安全钳制: 回答上限不得超过 ctx 剩余额度(否则 KV 写越界)
        if self.ctx_limit:
            room = self.ctx_limit - len(self.ids) - len(delta_ids) - 1
            if room < max_tokens:
                max_tokens = max(1, room)
        # 增量 prefill（多 token 一次前向, 复用 cache）
        if self.cache is None:
            lg, self.cache = self._forward(self.ids + delta_ids)
            self.ids = self.ids + delta_ids
        else:
            lg, self.cache = self._forward(delta_ids, cache=self.cache)
            self.ids = self.ids + delta_ids

        stopper = Stopper(chat_stop_ids(self.tok, self.fam),
                          tokenizer=self.tok)
        import time as _t
        sd = ByteStreamDecoder(self.tok, passthrough=("<think>", "</think>")) if stream else None
        t0 = _t.time()
        n_fwd = 1

        stopped = False
        try:
            if speculative:
                from .speculative import speculative_step
                self.cache["hist"] = list(self.ids)
                last = lg
                while len(out_ids) < max_tokens:
                    accepted, self.cache, last, _ = speculative_step(
                        self.m._llama, self.cache, last, max_draft=max_draft)
                    n_fwd += 1
                    for a in accepted[:max_tokens - len(out_ids)]:
                        out_ids.append(a)
                        self.ids.append(a)
                        self.cache["hist"].append(a)
                        if stream:
                            yield sd.feed([a])
                        if stopper.check(a):
                            stopped = True
                            break
                    if stopped or (stopper.buf and stopper.check(out_ids[-1])):
                        stopped = True
                        break
            else:
                from .chat import sample_with_penalties
                while len(out_ids) < max_tokens:
                    nid = sample_with_penalties(lg, out_ids + self.ids[-64:],
                                                temperature, top_k, top_p,
                                                repetition, rng=self.rng)
                    out_ids.append(nid)
                    self.ids.append(nid)
                    if stream:
                        yield sd.feed([nid])
                    if stopper.check(nid):
                        stopped = True
                        break
                    lg, self.cache = self._forward([nid], cache=self.cache)
                    n_fwd += 1
            completed = True
        finally:
            # 任何未正常完成的退出路径都回滚到本轮起点:
            #   - KeyboardInterrupt 落在生成器体内(异常传播经过 finally)
            #   - KeyboardInterrupt 落在消费方 -> 生成器收到 GeneratorExit
            #   - 其他异常 / 提前 close()
            # (回滚幂等: 截断到同一长度/指针重复执行无害)
            if not completed:
                self._rollback(snap)

        dt = _t.time() - t0
        out_trim = stopper.trim(out_ids)
        text = self.tok.decode(out_trim)
        self.turns += 1
        self.last_stats = {"tokens": len(out_trim), "seconds": dt,
                           "tok_per_s": len(out_trim) / max(dt, 1e-9),
                           "forwards": n_fwd,
                           # "stop"=命中停止序列/eos; "length"=撞 max_tokens 上限被截断
                           "stopped_by": "stop" if stopped else "length"}
        return text, self.last_stats
