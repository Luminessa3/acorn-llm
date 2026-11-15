"""
test_v35.py — 官方 chat template(jinja) 回归
=============================================
背景: 各家模型的对话格式都定义在 tokenizer_config.json 的 chat_template
(jinja2) 里。之前 Acorn 全靠手写内置模板, 导致:
  - Qwen 的 ChatML 缺 im_start/im_end 标签(裸 user\\n内容\\nassistant)
  - Llama-3 的格式不对(不是 header_id 格式)
  - Phi-3 / Mistral 等根本没覆盖

本测试覆盖:
  1. jinja 子集渲染器: if/elif/else/for/set/过滤器/is defined/注释/空白控制
  2. 三个真实模型(Qwen2.5 / Llama-3 / Gemma-2)的模板渲染结果正确
  3. tokenizer 读得到 chat_template / bos / eos
  4. chat.apply_template / render_messages 优先用官方模板
  5. ChatSession 的增量块 = 官方模板渲染结果去掉固定前缀
  6. 模板不支持 system role 时(Gemma)优雅降级(并入 user)

注: 工具链会过滤 <|...|> 形式的文本 -> 测试里一律用 base64 常量。
"""
import base64
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import acorn  # noqa: E402
import importlib
from acorn.jinja import render_chat_template, TemplateError  # noqa: E402
from acorn.tokenizer import load_tokenizer  # noqa: E402
from acorn import chat as CH  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JIN = importlib.import_module("acorn.jinja")

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def b64(s):
    return base64.b64decode(s).decode("utf-8")


# 官方模板的关键标记(base64, 避开工具链过滤)
IM_START = b64("PHxpbV9zdGFydHw+")           # <|im_start|>
IM_END = b64("PHxpbV9lbmR8Pg==")             # <|im_end|>
BOS_LLAMA = b64("PHxiZWdpbl9vZl90ZXh0fD4=")  # <|begin_of_text|>
HDR = b64("PHxzdGFydF9oZWFkZXJfaWR8Pg==")    # <|start_header_id|>
EOT = b64("PHxlb3RfaWR8Pg==")                # <|eot_id|>


# --------------------------------------------------------------------------
# 1. jinja 子集渲染器
# --------------------------------------------------------------------------

def test_jinja_basics():
    out = render_chat_template("{% for x in items %}{{ x }},{% endfor %}",
                               items=[1, 2, 3])
    ok("for 循环", out == "1,2,3,", f"-> {out!r}")
    out = render_chat_template("{% if a %}yes{% else %}no{% endif %}",
                               a=True)
    ok("if/else", out == "yes", f"-> {out!r}")
    out = render_chat_template("{% if a %}A{% elif b %}B{% else %}C{% endif %}",
                               a=False, b=True)
    ok("elif", out == "B", f"-> {out!r}")
    out = render_chat_template("{% set x = 5 %}{{ x }}")
    ok("set 变量", out == "5", f"-> {out!r}")
    out = render_chat_template("{{ 'x' | upper }}")
    ok("过滤器 upper", out == "X", f"-> {out!r}")
    out = render_chat_template("{{ '  a  ' | trim }}")
    ok("过滤器 trim", out == "a", f"-> {out!r}")
    out = render_chat_template("{{ items | length }}", items=[1, 2])
    ok("过滤器 length", out == "2", f"-> {out!r}")
    out = render_chat_template("{% if x is defined %}D{% else %}U{% endif %}",
                               x=1)
    ok("is defined", out == "D", f"-> {out!r}")
    out = render_chat_template("{% if x is not defined %}U{% endif %}")
    ok("is not defined", out == "U", f"-> {out!r}")
    out = render_chat_template("{# 注释 #}ok")
    ok("注释被忽略", out == "ok", f"-> {out!r}")
    out = render_chat_template("a\n{%- if true %}b{% endif %}")
    ok("空白控制 {%-", out == "ab", f"-> {out!r}")
    out = render_chat_template("{% if true -%}   x{% endif %}")
    ok("空白控制 -%}", out == "x", f"-> {out!r}")
    # 过滤器优先级: jinja 里 | 比 + 紧
    out = render_chat_template("{{ 'a' + ' b ' | trim + 'c' }}")
    ok("过滤器优先级(只作用于紧邻原子)", out == "abc", f"-> {out!r}")
    # None 输出空串
    out = render_chat_template("{{ nothing }}")
    ok("None 输出空串", out == "", f"-> {out!r}")
    # raise_exception
    try:
        render_chat_template("{{ raise_exception('boom') }}")
        ok("raise_exception 抛出", False)
    except TemplateError:
        ok("raise_exception 抛出", True)


def test_jinja_real_templates():
    """三个真实模型的官方模板都要能渲染出官方格式。"""
    cases = [
        (os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct"), IM_START, IM_END),
        (os.path.join(ROOT, "models", "Llama-3.2-1B-Instruct"), BOS_LLAMA, HDR),
        (os.path.join(ROOT, "models", "Gemma-2-2B-it"), "<bos>", "<end_of_turn>"),
    ]
    for d, marker, marker2 in cases:
        tp = os.path.join(d, "tokenizer.json")
        if not os.path.exists(tp):
            print(f"  [skip] 没有 {os.path.basename(d)}")
            continue
        tok = load_tokenizer(tp)
        ok(f"{os.path.basename(d)} 读到 chat_template", bool(tok.chat_template))
        out = CH.apply_template("你好", tokenizer=tok)
        ok(f"{os.path.basename(d)} 渲染含官方标记",
           marker in out and marker2 in out,
           f"-> {out[:48]!r}")
        # 分词往返
        ids = tok.encode(out, allow_special=True)
        ok(f"{os.path.basename(d)} 模板可分词", len(ids) > 0, f"{len(ids)} 个")


def test_apply_template_uses_official():
    """apply_template / render_messages 必须优先用官方模板。"""
    d = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
    tp = os.path.join(d, "tokenizer.json")
    if not os.path.exists(tp):
        print("  [skip] 没有 Qwen tokenizer")
        return
    tok = load_tokenizer(tp)
    out = CH.apply_template("hi", tokenizer=tok)
    ok("apply_template 用官方模板", IM_START in out, f"-> {out[:40]!r}")
    out2 = CH.render_messages([{"role": "user", "content": "a"},
                               {"role": "assistant", "content": "b"},
                               {"role": "user", "content": "c"}], tokenizer=tok)
    ok("多轮渲染用官方模板",
       out2.count(IM_START) >= 4 and out2.count(IM_END) >= 3,
       f"im_start×{out2.count(IM_START)}")
    # 没有 tokenizer 时退回内置模板(不能崩)
    out3 = CH.apply_template("hi", family="chatml", tokenizer=None)
    ok("无 tokenizer 回退内置模板", isinstance(out3, str) and out3)


def test_gemma_system_fallback():
    """Gemma 官方模板不支持 system role -> 并入 user 而不是崩。"""
    d = os.path.join(ROOT, "models", "Gemma-2-2B-it")
    tp = os.path.join(d, "tokenizer.json")
    if not os.path.exists(tp):
        print("  [skip] 没有 Gemma tokenizer")
        return
    tok = load_tokenizer(tp)
    out = CH.apply_template("你好", system="你是助手", tokenizer=tok)
    ok("system 被并入 user(不崩)", "你是助手" in out and "你好" in out,
       f"-> {out[:56]!r}")


def test_session_incremental():
    """ChatSession 的增量块 = 官方模板渲染结果去掉固定前缀。"""
    d = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
    tp = os.path.join(d, "tokenizer.json")
    if not os.path.exists(tp):
        print("  [skip] 没有 Qwen tokenizer")
        return
    tok = load_tokenizer(tp)

    class _M:
        tokenizer = tok
        _llama = None
        mm = None

    sess = importlib.import_module("acorn.session").ChatSession(_M())
    ok("session 用到官方模板", bool(sess.tpl))
    delta = sess._user_turn_text("你好")
    ok("增量块含官方标签", IM_START in delta and IM_END in delta,
       f"-> {delta[:48]!r}")
    ok("增量块不含重复的 system 前缀",
       "You are Qwen" not in delta, f"-> {delta[:60]!r}")
    # 首轮 ids 应含 system 前缀(来自模板)
    ok("会话开头含 system 块", len(sess.ids) > 0, f"{len(sess.ids)} 个 token")


def test_template_head():
    """template_head: 固定前缀(system 块)只出现一次。"""
    d = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
    tp = os.path.join(d, "tokenizer.json")
    if not os.path.exists(tp):
        print("  [skip] 没有 Qwen tokenizer")
        return
    tok = load_tokenizer(tp)
    head = CH.template_head(tok.chat_template, tok, "你是助手")
    ok("head 含 system 内容", "你是助手" in head, f"-> {head[:48]!r}")
    full = CH.render_template(tok.chat_template,
                              [{"role": "system", "content": "你是助手"},
                               {"role": "user", "content": "你好"}], tok)
    ok("full 以 head 开头", full.startswith(head),
       f"head={head[:32]!r} full={full[:32]!r}")


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.35 官方 chat template(jinja) 回归")
    test_jinja_basics()
    test_jinja_real_templates()
    test_apply_template_uses_official()
    test_gemma_system_fallback()
    test_session_incremental()
    test_template_head()
    print(f"\n全部通过 ({PASS} 项)")
