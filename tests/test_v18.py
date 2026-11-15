"""
test_v18.py — 颜色能力探测 + 回答上限(4096) + 上下文钳制
================================================================
背景: 用户终端不支持 ANSI 时, "\\x1b[2m"/"\\x1b[0m" 残片被当普通字符打印
(用户实测看到 "2m"/"0m")。v0.9.12: 自动探测终端能力, 不支持就一个转义都不发;
同时把回答上限默认改为 4096, 并加上下文安全钳制(上限不得超过 ctx 剩余额度)。
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _probe(env_extra, code):
    """在子进程里 import tui 并打印关键常量(隔离环境变量)。"""
    env = dict(os.environ)
    env.update(env_extra)
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    return r.stdout.strip(), r.stderr


def test_no_color_env():
    out, err = _probe({"NO_COLOR": "1"},
                      "import acorn.tui as t; print(repr(t.DIM), repr(t.RESET),"
                      " repr(t.BOLD))")
    assert out == "'' '' ''", f"NO_COLOR 下仍发 ANSI: {out} {err[:200]}"
    ok("NO_COLOR=1 -> 不发任何 ANSI", True)


def test_acorn_no_color_env():
    out, _ = _probe({"ACORN_NO_COLOR": "1"},
                    "import acorn.tui as t; print(repr(t.CYAN))")
    assert out == "''", out
    ok("ACORN_NO_COLOR=1 -> 不发 ANSI", True)


def test_not_a_tty():
    """输出被管道/重定向时(非 tty) -> 纯文本, 无转义残片。"""
    out, _ = _probe({}, "import acorn.tui as t; print(repr(t.DIM))")
    # 子进程 stdout 是管道 -> 非 tty -> 应禁色
    assert out == "''", f"非 tty 仍发 ANSI: {out}"
    ok("非 tty(管道/重定向) -> 无 ANSI 残片", True)


def test_force_color():
    out, _ = _probe({"ACORN_FORCE_COLOR": "1"},
                    "import acorn.tui as t; print(repr(t.DIM))")
    assert out == "'\\x1b[2m'", out
    ok("ACORN_FORCE_COLOR=1 -> 强制彩色", True)


def test_no_ansi_residue_in_output():
    """整条渲染路径的输出里不得出现裸的 ANSI 残片(除合法转义)。"""
    code = (
        "import io,sys,acorn.tui as t\n"
        "md=t.LiveMarkdownStream(); cap=io.StringIO(); old=sys.stdout\n"
        "sys.stdout=cap\n"
        "try:\n"
        "    md.feed('## 标题\\n正文 **粗体** `代码`\\n')\n"
        "    md.flush()\n"
        "finally:\n"
        "    sys.stdout=old\n"
        "s=cap.getvalue()\n"
        "import re\n"
        "print(len(re.findall(r'(?<!\\x1b)\\[\\d+m', s)))\n"
    )
    out, err = _probe({"NO_COLOR": "1"}, code)
    assert out == "0", f"出现裸 ANSI 残片: {out} {err[:200]}"
    ok("渲染输出无裸 ANSI 残片", True)


def test_default_max_tokens_4096():
    import acorn.__main__ as cli
    parser = cli._build_parser()
    args = parser.parse_args(["chat"])
    assert args.max_tokens == 4096, args.max_tokens
    assert args.ctx == 4096, args.ctx
    args2 = parser.parse_args(["serve"])
    assert args2.ctx == 4096, args2.ctx
    ok("默认回答上限/上下文 = 4096", True)


def test_chat_not_forced_raw():
    """回归: `acorn chat` 曾被强制 --raw(v0.9.12 前) -> Markdown 渲染被绕过。"""
    import acorn.__main__ as cli
    import acorn.chat_cli as cc
    captured = {}
    orig = cc.main

    def fake_main(argv):
        captured["argv"] = list(argv)
        return 0

    cc.main = fake_main
    try:
        cli.main(["chat", "--model-dir", "X"])
    finally:
        cc.main = orig
    argv = captured.get("argv", [])
    assert "--raw" not in argv, f"仍被强制 --raw: {argv}"
    assert "--max-tokens" in argv and "4096" in argv, argv
    ok("acorn chat 不再强制 --raw", True, f"({argv})")


def test_ctx_clamp():
    """回答上限不得超过 ctx 剩余额度(否则 KV 写越界)。"""
    D = os.path.join(ROOT, "models", "Qwen2.5-0.5B")
    if not os.path.exists(os.path.join(D, "qwen.acorn")):
        print("  [skip] 无 Qwen2.5-0.5B 模型")
        return
    from acorn.session import ChatSession
    m = acorn.load(os.path.join(D, "qwen.acorn"),
                   tokenizer_path=os.path.join(D, "tokenizer.json"), ctx=256)
    sess = ChatSession(m, ctx_limit=256)
    # 请求 4096 但 ctx 只有 256 -> 必须被钳制, 且不越界
    for _ in sess.send("讲个长故事", max_tokens=4096, temperature=0.0,
                       stream=False):
        pass
    assert sess.last_stats["tokens"] <= 256, sess.last_stats
    assert len(sess.ids) <= 256, len(sess.ids)
    ok("上下文钳制(<= ctx)", True, f"({sess.last_stats['tokens']} tok)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.18 颜色探测 + 上限/钳制自测")
    test_no_color_env()
    test_acorn_no_color_env()
    test_not_a_tty()
    test_force_color()
    test_no_ansi_residue_in_output()
    test_default_max_tokens_4096()
    test_ctx_clamp()
    print(f"\n全部通过 ({PASS} 项)")
