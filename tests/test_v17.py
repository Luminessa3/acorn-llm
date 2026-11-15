"""
test_v17.py — 流式 Markdown 渲染器(完整行内样式) + 回答上限提示
================================================================
背景: v0.9.10 前 LiveMarkdownStream 只做结构样式(标题/列表/代码块),
行内 **粗体** / *斜体* / `代码` / [链接] 全部原样输出 —— 用户实测不满。
v0.9.11 改为"标记延迟闭合缓冲": 纯文本逐字即出, 标记闭合即整段着色,
未闭合原样吐出。另: 回答撞 max_tokens 上限时 stats 报 stopped_by="length"。
"""
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn.tui import (LiveMarkdownStream, BOLD, ITALIC, CYAN, GREEN,
                       YELLOW, MAGENTA, UNDERLINE, RESET)  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def render(text, chunk=3):
    md = LiveMarkdownStream()
    old, cap = sys.stdout, io.StringIO()
    sys.stdout = cap
    try:
        for i in range(0, len(text), chunk):
            md.feed(text[i:i + chunk])
        md.flush()
    finally:
        sys.stdout = old
    return cap.getvalue()


DOC = (
    "## 标题二\n### 三级\n普通 **加粗** 与 *斜体* 与 `行内代码` 完。\n"
    "- 苹果\n- 香蕉\n  - 嵌套\n1. 第一 **强**\n2. 第二\n> 引用行\n\n"
    "```python\ndef add(a, b):\n    return a + b\n```\n"
    "链接 [点这里](https://example.com) 尾。\n"
    "未闭合: **这行没闭合\n2023 年 5 月\n-5 摄氏度\n3 * 4 * 5 = 60\n尾行。\n"
)


def test_structural():
    out = render(DOC)
    assert f"{BOLD}{YELLOW}标题二{RESET}" in out, out[:200]
    assert f"{BOLD}{MAGENTA}三级{RESET}" in out
    assert f"{GREEN}•{RESET} 苹果" in out and f"{GREEN}•{RESET} 香蕉" in out
    assert "\n  " + f"{GREEN}•{RESET} 嵌套" in out or f"  {GREEN}•{RESET} 嵌套" in out
    assert f"{GREEN}1.{RESET} 第一" in out and f"{GREEN}2.{RESET} 第二" in out
    assert f"{MAGENTA}▌{RESET} 引用行" in out
    ok("结构样式(标题/列表/嵌套/有序/引用)", True)


def test_inline():
    out = render(DOC)
    assert f"{BOLD}加粗{RESET}" in out, out[:300]
    assert f"{ITALIC}斜体{RESET}" in out
    assert f"{CYAN}`行内代码`{RESET}" in out
    assert f"{UNDERLINE}点这里{RESET}" in out and "https://example.com" in out
    ok("行内样式(粗/斜/码/链接)", True)


def test_no_false_positive():
    out = render(DOC)
    assert "3 * 4 * 5 = 60" in out, "乘号被误判"
    assert "-5 摄氏度" in out and "2023 年" in out, "数字/负数行被误判"
    ok("防误判(乘号/负数/年份)", True)


def test_unclosed_not_swallowed():
    out = render(DOC)
    assert "**这行没闭合" in out, "未闭合标记内容被吞"
    # 行不粘连
    assert "这行没闭合\n2023 年" in out
    ok("未闭合标记原样保留", True)


def test_code_block():
    out = render(DOC)
    assert "def add(a, b):" in out and "return a + b" in out
    # 代码行整体着色(不再逐字符包 ANSI)
    assert f"{CYAN}def add(a, b):{RESET}" in out
    ok("代码块(整行着色)", True)


def test_chunk_boundaries():
    """标记跨 chunk(1字符/1字符喂)不丢不粘。"""
    out = render(DOC, chunk=1)
    assert f"{BOLD}加粗{RESET}" in out
    assert f"{GREEN}•{RESET} 苹果" in out
    assert "**这行没闭合" in out
    ok("跨 chunk 一致", True)


def test_stopped_by():
    """撞 max_tokens 上限 -> stopped_by='length'; 正常 eos -> 'stop'。"""
    D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "models", "Qwen2.5-0.5B")
    if not os.path.exists(os.path.join(D, "qwen.acorn")):
        print("  [skip] 无 Qwen2.5-0.5B 模型")
        return
    from acorn.session import ChatSession
    m = acorn.load(os.path.join(D, "qwen.acorn"),
                   tokenizer_path=os.path.join(D, "tokenizer.json"), ctx=512)
    sess = ChatSession(m)
    # max_tokens=1: 第一个 token 后必然因上限退出 -> length
    for _ in sess.send("讲个故事", max_tokens=1, temperature=0.0, stream=False):
        pass
    assert sess.last_stats["stopped_by"] == "length", sess.last_stats
    # 正常轮: 模型自然停止(eos/停止序列) -> stop
    for _ in sess.send("你好", max_tokens=64, temperature=0.0, stream=False):
        pass
    assert sess.last_stats["stopped_by"] == "stop", sess.last_stats
    ok("stopped_by(length/stop)", True,
       f"(1 tok->{sess.last_stats['tokens']} tok)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.17 Markdown 渲染 + 上限提示自测")
    test_structural()
    test_inline()
    test_no_false_positive()
    test_unclosed_not_swallowed()
    test_code_block()
    test_chunk_boundaries()
    test_stopped_by()
    print(f"\n全部通过 ({PASS} 项)")
