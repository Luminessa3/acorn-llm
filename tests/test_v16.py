"""
test_v16.py — think done 位置修复回归
=======================================
背景: Qwen3 的 </think> 是 special token, 流式解码器曾把它整个丢弃,
ThinkStream 只能靠空行猜边界; 而思考内部的 "\\n\\n\\n"（整块 token）触发
"双空行必切" -> think done 打在思考中途, 思考后半段被当正文渲染（用户实测）。

修复:
  1. ByteStreamDecoder(passthrough=...) —— special token 以文本透传
  2. ThinkStream: 显式 </think> 优先精确切换
  3. 空行启发式加 >600 字符门槛（不再"必切"）
  4. thinking 态重复 <think> 静默吞掉
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn.tui import ThinkStream  # noqa: E402
from acorn.tokenizer import ByteStreamDecoder  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


P1 = ("Okay, the user said 不错不错 which means not bad in Chinese. They seem "
      "to be responding playfully. Let me keep the tone light and friendly. "
      "Since they are using a mix of English and Chinese, maybe they are from "
      "China or speak both languages")[:238]
P2 = ".I should acknowledge their comment with a smiley emoji and invite them."
ANS = "哈哈，你这么一说，我都有点不好意思了！"


class _Tok:
    """最小 fake: decoder(id->token字节串) + special(text->id)。"""

    def __init__(self):
        # 词表: 1->"a", 2->"b"（字节级）; 998/999 是 special（不在 decoder）
        self.decoder = {1: "a", 2: "b"}
        self.special = {"<think>": 998, "</think>": 999, "<|im_end|>": 990}


def _feed(chunks):
    ts = ThinkStream(echo=False, initial="thinking")
    pos = None
    fed = 0
    vis_parts = []
    for c in chunks:
        vis_parts.append(ts.feed(c))
        fed += len(c)
        if ts.mode == "answer" and pos is None:
            pos = fed
    return ts, pos, "".join(vis_parts)


def test_decoder_passthrough():
    tok = _Tok()
    # 1) 旧默认行为不变: special 被丢弃
    sd = ByteStreamDecoder(tok)
    assert sd.feed([1, 999, 2]) == "ab", repr(sd.feed([1, 999, 2]))
    ok("无 passthrough: special 仍丢弃（向后兼容）", True)

    # 2) passthrough: 标签文本按序透传
    sd = ByteStreamDecoder(tok, passthrough=("<think>", "</think>"))
    out = sd.feed([1, 999, 2])
    assert out == "a</think>b", repr(out)
    ok("passthrough: </think> 按序透传", True)

    # 3) 白名单外的 special 仍丢弃
    sd = ByteStreamDecoder(tok, passthrough=("</think>",))
    out = sd.feed([1, 990, 2])
    assert out == "ab", repr(out)
    ok("passthrough: 白名单外仍丢弃", True)

    # 4) UTF-8 多字节跨 token + 标签交织（passthrough 不得扰动增量解码状态）
    #    真实场景: "你"(E4 BD A0) 拆成 [E4 BD] + [A0] 两个普通 token,
    #    标签只能出现在完整字符之间（special token 是原子的, 模型不会劈开字符插标签）
    from acorn.tokenizer import _BYTE_DECODER
    enc = {v: k for k, v in _BYTE_DECODER.items()}   # byte -> 字节级字符

    class _Tok2(_Tok):
        def __init__(self):
            super().__init__()
            self.decoder = {1: enc[0xE4] + enc[0xBD], 2: enc[0xA0], 3: "!"}
    sd = ByteStreamDecoder(_Tok2(), passthrough=("</think>",))
    out = sd.feed([1, 2, 999, 3])          # "你" 的两半 + 标签 + "!"
    assert out == "你</think>!", repr(out)
    ok("passthrough: UTF-8 跨 token 顺序保持", True)


def test_think_mid_newlines_not_switch():
    """用户实测场景: \\n\\n\\n 整块到达于思考中途（238 字符处）不得切换。"""
    ts, pos, _ = _feed([P1, "\n\n\n", ".I", P2[2:], "\n\n\n", ANS])
    assert pos is None or pos >= len(P1) + 3 + len(P2) - 8, f"早切于 {pos}"
    assert ts.mode in ("thinking", "answer")
    ok("思考中途 \\n\\n\\n 不再误切", True,
       f"(238 字符处整块到达, 切换点={pos})")

    # 跨块劈开的 \n\n\n 同样不误切
    ts2, pos2, _ = _feed([P1, "\n", "\n\n", P2, "\n\n", "\n", ANS])
    assert pos2 is None or pos2 >= len(P1) + 3 + len(P2) - 8, f"早切于 {pos2}"
    ok("跨块 \\n\\n\\n 不误切", True, f"(切换点={pos2})")


def test_explicit_tag_precise_switch():
    """显式 </think> 精确切换 —— 即使其前思考里有 \\n\\n\\n。"""
    chunks = [P1, "\n\n\n", P2, "</think>", "\n\n", ANS]
    ts, pos, vis = _feed(chunks)
    expect = len(P1) + 3 + len(P2)
    assert pos is not None and abs(pos - expect) <= 8, f"pos={pos} 期望≈{expect}"
    # 标签本身不得出现在可见文本里
    assert "</think>" not in vis, repr(vis[:80])
    ok("显式 </think> 精确切换", True, f"(切换点={pos})")


def test_long_think_fallback_kept():
    """兜底规则保留: 思考 >600 字符后的空行（无标签时）仍切换。"""
    long_think = "思" * 650
    ts, pos, _ = _feed([long_think, "\n\n", ANS])
    assert pos is not None and abs(pos - 650) <= 8, f"pos={pos}"
    ok("长思考+空行兜底保留", True, f"(切换点={pos})")

    # 双空行兜底同样保留
    ts2, pos2, _ = _feed([long_think, "\n\n\n", ANS])
    assert pos2 is not None and abs(pos2 - 650) <= 8, f"pos={pos2}"
    ok("长思考+双空行兜底保留", True, f"(切换点={pos2})")


def test_duplicate_open_tag_swallowed():
    """thinking 态重复 <think> 不显示。"""
    ts, pos, vis = _feed([P1[:50], "<think>", P1[50:], "</think>", ANS])
    assert "<think>" not in vis, repr(vis[:80])
    ok("重复 <think> 静默吞掉", True)


def test_finish_fallback():
    """流结束时仍在 thinking -> finish() 打 think done 并转 answer。"""
    ts = ThinkStream(echo=False, initial="thinking")
    ts.feed(P1 + "\n\n\n" + P2)      # 全程无标签、短于 600 -> 不切
    assert ts.mode == "thinking"
    ts.finish()
    assert ts.mode == "answer"
    ok("finish() 兜底", True)


def test_stray_close_tag_swallowed():
    """answer 态的游离 </think> 不得泄漏到可见文本（v0.9.9 实测泄漏）。"""
    # 长思考(>600)+段内空行 -> 启发式先切; 随后到达的真 </think> 必须被吞掉
    ts = ThinkStream(echo=False, initial="thinking")
    vis = ""
    for c in ["思考。" * 250, "\n\n", "提前切到的正文。", "</think>", "\n\n", ANS]:
        vis += ts.feed(c)
    assert "</think>" not in vis, repr(vis[-120:])
    ok("answer 态游离 </think> 不泄漏", True)


def test_blank_fallback_off_waits_for_tag():
    """blank_fallback=False（词表含 </think> 的模型）: 只认标签, 空行不切。"""
    ts = ThinkStream(echo=False, initial="thinking", blank_fallback=False)
    vis = ""
    pos = None
    fed = 0
    chunks = ["思考。" * 250, "\n\n", "继续思考的段落。", "</think>", "\n\n", ANS]
    for c in chunks:
        vis += ts.feed(c)
        fed += len(c)
        if ts.mode == "answer" and pos is None:
            pos = fed
    assert pos is not None, "标签必须触发切换"
    expect = len("思考。" * 250) + 2 + len("继续思考的段落。")
    assert abs(pos - expect) <= 9, f"pos={pos} 期望≈{expect}"
    assert "</think>" not in vis
    ok("blank_fallback=False: 空行不切/标签精确切", True, f"(切换点={pos})")


def test_show_think_hidden():
    """show_think=False: 思考内容不显示, think done 仍出现且带字数。"""
    ts = ThinkStream(echo=False, initial="thinking", show_think=False,
                     blank_fallback=False)
    vis = ""
    for c in ["秘密思考内容。" * 30, "</think>", ANS]:
        vis += ts.feed(c)
    assert "秘密思考内容" not in vis, repr(vis[:80])
    assert ANS in vis
    ok("show_think=False 隐藏思考保留正文", True)


def test_reenter_thinking():
    """answer 态出现新 <think> -> 重新进入思考块。"""
    ts = ThinkStream(echo=False, initial="thinking", blank_fallback=False)
    vis = ""
    modes = []
    for c in ["思考A", "</think>", "答案一。", "<think>", "思考B", "</think>", "答案二。"]:
        vis += ts.feed(c)
        modes.append(ts.mode)
    assert modes[1] == "answer" and modes[3] == "thinking" and modes[-1] == "answer"
    assert "</think>" not in vis and "<think>" not in vis
    ok("answer 态 <think> 重新进入思考", True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.16 think done 位置修复回归")
    test_decoder_passthrough()
    test_think_mid_newlines_not_switch()
    test_explicit_tag_precise_switch()
    test_long_think_fallback_kept()
    test_duplicate_open_tag_swallowed()
    test_finish_fallback()
    test_stray_close_tag_swallowed()
    test_blank_fallback_off_waits_for_tag()
    test_show_think_hidden()
    test_reenter_thinking()
    print(f"\n全部通过 ({PASS} 项)")
