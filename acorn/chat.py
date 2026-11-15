"""
acorn.chat — 对话层（模板 / 采样惩罚 / 停止序列）
===================================================
让 Instruct 模型真正"聪明"起来的三件套:

  1. Chat 模板: Instruct 模型在裸续写下严重偏离训练分布
     （Qwen-Instruct 必须用 ChatML 格式, 否则输出质量腰斩）
  2. 重复惩罚: 自回归模型没有惩罚时会陷入 "nues nues nues"
  3. 停止序列: 对话结束符 (<|im_end|>) 处干净收尾

模板策略: 优先读 tokenizer_config.json 的 chat_template (jinja 子集),
回退到按模型家族识别的内置模板 (ChatML / Llama-3 / Vicuna)。
"""
from __future__ import annotations

import json
import os
import re

# --------------------------------------------------------------------------
# 内置模板（按家族）
# --------------------------------------------------------------------------

BUILTIN_TEMPLATES = {
    # Qwen / Yi / InternLM 系
    "chatml": (
        "<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    # Llama-3 系
    "llama3": (
        "<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    ),
    # Llama-2 chat
    "llama2": "[INST] {prompt} [/INST]",
    # 通用裸续写
    "raw": "{prompt}",
}

FAMILY_HINTS = {
    "chatml": ("<|im_start|>",),
    "llama3": ("<|begin_of_text|>", "<|start_header_id|>"),
    "llama2": ("[INST]",),
    "gemma": ("<start_of_turn>",),
}


def detect_family(special_tokens) -> str:
    """从特殊 token 集合识别模板家族。"""
    toks = set(special_tokens or [])
    for fam, hints in FAMILY_HINTS.items():
        if any(h in toks for h in hints):
            return fam
    return "raw"


def bos_prefix(tokenizer) -> str:
    """取 "<bos>" 文本（分词器里有才加）。

    Gemma 必须以 <bos> 开头（官方 chat_template 第一句就是 {{ bos_token }}），
    少了它模型会输出乱码（实测：中文提问直接吐 "* * * *"）。
    """
    if tokenizer is None:
        return ""
    if "<bos>" in getattr(tokenizer, "special", {}):
        return "<bos>"
    return ""


# --------------------------------------------------------------------------
# 官方 jinja 模板（首选）
# --------------------------------------------------------------------------

def get_chat_template(tokenizer):
    """取分词器上的官方对话模板（没有则 None）。"""
    if tokenizer is None:
        return None
    tpl = getattr(tokenizer, "chat_template", None)
    return tpl if isinstance(tpl, str) and tpl.strip() else None


def render_template(template, messages, tokenizer=None, add_generation_prompt=True):
    """用官方 jinja 模板渲染对话。

    模板自己抛异常(如 Gemma 不支持 system role)时, 把 system 并进 user
    再渲染一次 —— 官方行为是"报错", 但对本地工具来说"能跑"更重要。
    """
    from .jinja import TemplateError, render_chat_template
    bos = getattr(tokenizer, "bos_token", "") or ""
    eos = getattr(tokenizer, "eos_token", "") or ""
    msgs = []
    for m in (messages or []):
        if isinstance(m, dict):
            msgs.append({"role": m.get("role", "user"),
                         "content": m.get("content", "")})
        else:
            msgs.append(m)
    kw = dict(add_generation_prompt=add_generation_prompt,
              bos_token=bos, eos_token=eos)
    try:
        return render_chat_template(template, msgs, **kw)
    except TemplateError:
        merged = _merge_system_into_user(msgs)
        if merged is None:
            raise
        return render_chat_template(template, merged, **kw)


def _merge_system_into_user(msgs):
    """system 消息并入第一条 user（返回 None 表示没有 system 可并）。"""
    out = []
    sys_text = ""
    has_sys = False
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "system":
            sys_text += (m.get("content") or "")
            has_sys = True
            continue
        out.append(m)
    if not has_sys:
        return None
    if out:
        first = dict(out[0])
        first["content"] = (sys_text + "\n" + (first.get("content") or "")
                            ).strip()
        out[0] = first
    else:
        out = [{"role": "user", "content": sys_text}]
    return out


def template_head(template, tokenizer, system=None):
    """对话"开头"部分(只含 system 块, 不含用户内容)。

    增量推理时用它当会话前缀: 后续每轮只追加"用户块 + assistant 开头"。

    怎么精确拿到"system 块"? 模板里可能**自带默认 system**(Qwen 就是:
    没有 system 消息时会插入 "You are Qwen..."), 所以不能简单地渲染
    一条空消息 —— 用**哨兵标记**探针: 渲染一条内容为哨兵的用户消息,
    哨兵之前的内容就是固定前缀。
    """
    MARK = "\x00ACORN_HEAD\x00"
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": MARK})
    try:
        probe = render_template(template, msgs, tokenizer,
                                add_generation_prompt=False)
    except Exception:
        return ""
    i = probe.find(MARK)
    if i < 0:
        return ""
    return probe[:i]


def render_messages(messages, family: str = None, tokenizer=None) -> str:
    """把 OpenAI 风格的消息列表渲染成该模型家族的对话前缀。

    之前服务端对**所有**模型都拼 ChatML 风格("role\\ncontent")，
    这对 Qwen 系没问题, 但 Llama3 / Llama2 会完全跑偏(它们的格式完全不同)。
    这里按家族分别渲染:
      chatml : <|im_start|>role\\ncontent<|im_end|>\\n ...
      llama3  : <|start_header_id|>role<|end_header_id|>\\n\\ncontent<|eot_id|> ...
      llama2  : [INST] content [/INST]
      raw     : 裸续写
    **有官方 jinja 模板时优先用模板**（v0.11.19 起）—— 手写模板永远对不上官方。
    """
    tpl = get_chat_template(tokenizer)
    if tpl:
        try:
            return render_template(tpl, messages, tokenizer)
        except Exception:
            pass    # 模板不支持 -> 回退内置模板
    if family is None:
        family = detect_family(
            tokenizer.special.keys() if tokenizer else None)
    out = []
    for m in messages or []:
        role = m.get("role", "user")
        content = m.get("content", "")
        if family == "chatml":
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        elif family == "llama3":
            out.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n"
                       f"{content}<|eot_id|>")
        elif family == "gemma":
            # Gemma 官方模板: <bos><start_of_turn>user\n…<end_of_turn>\n
            #                 <start_of_turn>model\n
            # 注意 Gemma 不支持 system role（官方模板直接 raise_exception），
            # 这里把 system 内容并入 user 轮，避免模型跑飞。
            bos = bos_prefix(tokenizer)
            gemma_role = "model" if role == "assistant" else role
            if role == "system":
                gemma_role = "user"
            out.append(f"{bos}<start_of_turn>{gemma_role}\n{content}<end_of_turn>\n")
            if bos:
                bos = ""      # bos 只在第一轮加一次
        elif family == "llama2":
            if role == "system":
                out.append(f"[INST] <<SYS>>\n{content}\n<</SYS>>\n\n")
            elif role == "user":
                out.append(f"[INST] {content} [/INST]")
            else:
                out.append(f" {content} </s><s>")
        else:
            out.append(f"{role}\n{content}\n")
    if family == "chatml":
        out.append("<|im_start|>assistant\n")
    elif family == "llama3":
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    elif family == "gemma":
        out.append("<start_of_turn>model\n")
    elif family == "llama2":
        pass
    else:
        out.append("assistant\n")
    return "".join(out)


def apply_template(prompt: str, family: str = None,
                   system: str = None, tokenizer=None) -> str:
    """构造对话前缀。system 仅 ChatML/Llama3 支持。

    有官方 jinja 模板时优先用模板（各家格式只有官方模板是对的）。
    """
    tpl = get_chat_template(tokenizer)
    if tpl:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        try:
            return render_template(tpl, msgs, tokenizer)
        except Exception:
            pass
    if family is None:
        family = detect_family(
            tokenizer.special.keys() if tokenizer else None)
    if family == "chatml":
        sys_part = (f"<|im_start|>system\n{system}<|im_end|>\n"
                    if system else "")
        return (sys_part + BUILTIN_TEMPLATES["chatml"].format(prompt=prompt))
    if family == "llama3":
        sys_part = (f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
                    if system else "")
        return sys_part + BUILTIN_TEMPLATES["llama3"].format(prompt=prompt)
    if family == "gemma":
        # Gemma: <bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n
        bos = bos_prefix(tokenizer)
        return (f"{bos}<start_of_turn>user\n{prompt}<end_of_turn>\n"
                f"<start_of_turn>model\n")
    return BUILTIN_TEMPLATES.get(family, "{prompt}").format(prompt=prompt)


# --------------------------------------------------------------------------
# 重复惩罚采样（替换/增强 ops.sample_topk）
# --------------------------------------------------------------------------

def apply_penalties(logits, generated_ids, repetition=1.15,
                    frequency=0.0, presence=0.0, recent_window=256):
    """对 logits 施加采样惩罚（就地修改并返回）。

    repetition (CTRL 论文式): 已出现 token 的 logit 除以 penalty(正值)/乘(负值)
    frequency/presence (OpenAI 式): 按 出现次数/是否出现 线性惩罚
    recent_window: 只考虑最近 N 个 token（长文防过度惩罚）
    """
    if not generated_ids or (repetition <= 1.0 and frequency == 0 and presence == 0):
        return logits
    import numpy as np
    recent = list(generated_ids[-recent_window:])
    counts = {}
    for t in recent:
        counts[t] = counts.get(t, 0) + 1
    for t, c in counts.items():
        if t >= len(logits):
            continue
            # repetition
        if repetition > 1.0:
            v = logits[t]
            logits[t] = v / repetition if v > 0 else v * repetition
        # frequency / presence
        if frequency:
            logits[t] -= frequency * c
        if presence:
            logits[t] -= presence
    return logits


def sample_with_penalties(logits, generated_ids, temperature=0.7, top_k=40,
                          top_p=None, repetition=1.15, frequency=0.0,
                          presence=0.0, rng=None):
    """带惩罚的采样入口。"""
    import random as _random
    import numpy as np
    from ._ops import sample_topk

    rng = rng or _random.Random()
    lg = np.array(logits, dtype="float64", copy=True)
    lg = apply_penalties(lg, generated_ids, repetition, frequency, presence)
    return sample_topk(lg, temperature, top_k, rng, top_p=top_p)


# --------------------------------------------------------------------------
# 停止序列
# --------------------------------------------------------------------------

class Stopper:
    """多停止序列检测（在 id 层面增量匹配）。"""

    def __init__(self, stop_ids, tokenizer=None, stop_strings=()):
        self.seqs = [list(s) for s in stop_ids if len(s) > 0]
        self.tok = tokenizer
        self.stop_strings = list(stop_strings)
        self.buf = []

    def check(self, new_id) -> bool:
        """追加新 token, 判断是否命中停止。"""
        self.buf.append(int(new_id))
        for seq in self.seqs:
            if len(self.buf) >= len(seq) and \
                    self.buf[-len(seq):] == seq:
                return True
        if self.stop_strings and self.tok is not None:
            text = self.tok.decode(self.buf)
            for s in self.stop_strings:
                if s and s in text:
                    return True
        if len(self.buf) > 64:
            self.buf = self.buf[-32:]
        return False

    def trim(self, ids):
        """从最终输出中截掉停止序列。"""
        for seq in self.seqs:
            if len(ids) >= len(seq) and ids[-len(seq):] == seq:
                return ids[:-len(seq)]
        return ids


def chat_stop_ids(tokenizer, family=None) -> list:
    """按家族返回默认停止序列（id 列表）。"""
    fam = family or detect_family(
        tokenizer.special.keys() if tokenizer else None)
    cand = {
        "chatml": ["<|im_end|>", "<|im_start|>"],
        "llama3": ["<|eot_id|>", "<|end_of_text|>"],
        "llama2": ["</s>"],
        "gemma": ["<end_of_turn>", "<eos>"],
    }.get(fam, [])
    out = []
    for s in cand:
        tid = tokenizer.special.get(s) if tokenizer else None
        if tid is not None:
            out.append([int(tid)])
    return out
