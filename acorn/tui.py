"""
acorn.tui — 终端 UI（思考态 + Markdown 渲染, 零依赖 ANSI）
============================================================
1. 思考流: <think> 内容以深灰显示, 头部 [thinking...] 动态变 [think done]
2. Markdown 终端渲染: 粗体/斜体/行内码/代码块/标题/列表
   （opencode 风格; 纯 ANSI, 无第三方依赖）
"""
from __future__ import annotations

import os
import re
import sys

# ---- 颜色能力探测 ----
# 终端不支持 ANSI 时(老 conhost / 输出重定向 / 日志查看器), 转义序列会被
# 当普通字符打印出来(用户会看到 "\x1b[2m" 的残片)。故: 不支持就一个都不发。
def _color_enabled() -> bool:
    if os.environ.get("NO_COLOR") or os.environ.get("ACORN_NO_COLOR"):
        return False
    if os.environ.get("ACORN_FORCE_COLOR"):
        return True
    try:
        if not sys.stdout.isatty():
            return False
    except Exception:
        return False
    if os.name != "nt":
        return True
    # Windows: 尝试开启 VT 序列处理(Win10+); 失败则交给 colorama, 都没有就禁色
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        if mode.value & 0x0004:          # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            return True
        return bool(k32.SetConsoleMode(h, mode.value | 0x0004))
    except Exception:
        return False


_COLOR = _color_enabled()

# 清洗"模型输出里混进来的 ANSI 转义"：模型可能学会输出终端控制码,
# 在不渲染 ANSI 的终端/日志查看器里会显示成 "2m" / "0m" 残片。
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def strip_ansi(text: str) -> str:
    """去掉完整的 ANSI 转义序列（跨 chunk 的残片由调用方缓冲处理）。"""
    return _ANSI_RE.sub("", text)


def _ansi_split_tail(text: str):
    """返回 (清洗后的文本, 尾部不完整的转义残片)。"""
    i = text.rfind("\x1b")
    if i >= 0:
        return text[:i], text[i:]
    return text, ""

if os.name == "nt" and _COLOR:
    # 老控制台但 colorama 可用 -> 让 colorama 负责转换(它会吃掉 ANSI)
    try:
        if sys.stdout.isatty():
            import colorama  # noqa: F401
            colorama.just_fix_windows_console()
    except Exception:
        pass

# ---- ANSI ----
DIM = "\x1b[2m" if _COLOR else ""
BOLD = "\x1b[1m" if _COLOR else ""
ITALIC = "\x1b[3m" if _COLOR else ""
UNDERLINE = "\x1b[4m" if _COLOR else ""
CYAN = "\x1b[36m" if _COLOR else ""
GREEN = "\x1b[32m" if _COLOR else ""
YELLOW = "\x1b[33m" if _COLOR else ""
MAGENTA = "\x1b[35m" if _COLOR else ""
BLUE = "\x1b[34m" if _COLOR else ""
RESET = "\x1b[0m" if _COLOR else ""


# --------------------------------------------------------------------------
# 思考流状态机
# --------------------------------------------------------------------------

class ThinkStream:
    """跟踪 <think>...</think>: 思考中输出深灰, 完成后打印 [think done] 并切正常色。

    Qwen3 的 think 标签可能是独立 special token 或普通文本 —— 两者都处理:
    feed() 收"已解码文本增量", 返回 (visible_text, state_change)。
    """

    def __init__(self, echo=True, initial="pre", blank_fallback=True,
                 show_think=True):
        self.mode = initial        # pre -> thinking -> answer（模板注入时直接 thinking）
        self.buf = ""               # 未判定的尾巴（标签可能跨 chunk）
        self.echo = echo
        self._ansi_buf = ""         # 跨 chunk 的不完整 ANSI 残片
        # 空行兜底开关: 模型词表含 </think> 时必须关掉 ——
        # 启发式在思考段内空行处提前切到 answer 后, 真 </think> 到达时会被当正文
        # 泄漏显示(v0.9.9 实测)。tag 会由解码器透传精确到达, 无需猜。
        self.blank_fallback = blank_fallback
        self.show_think = show_think   # False: 思考内容吞掉不显示(只留 think done 行)
        self._think_len = 0         # 已输出的思考字符数（用于单空行兜底判定）
        if initial == "thinking" and echo:
            print(f"{DIM}{ITALIC}thinking...{RESET}\n{DIM}", end="", flush=True)

    def label(self, text: str):
        if self.echo:
            print(text, end="", flush=True)

    def feed(self, chunk: str) -> str:
        """输入解码文本增量, 返回应显示的文本（已含 ANSI, 连续段合并包裹）。

        闭标签双通道:
          a) 显式 "</think>"（special token 或文本拼接）
          b) 启发式: thinking 态遇 "\\n\\n"（Qwen3 思考与答案的分隔空行）
             —— 量化模型经常吞掉闭标签, 但 \\n\\n 分隔符始终存在（实测）
        """
        out = []
        # 清掉模型输出里混入的 ANSI（否则在不渲染 ANSI 的终端会看到 "2m" 残片）
        if chunk:
            chunk = strip_ansi(self._ansi_buf + chunk)
            chunk, self._ansi_buf = _ansi_split_tail(chunk)
        data = self.buf + chunk
        self.buf = ""
        i = 0
        run = []
        run_is_think = (self.mode == "thinking")
        while i < len(data):
            tag = self._match_tag(data, i)
            if tag:
                t = tag[0]
                if t == "open":
                    if self.mode == "thinking":
                        i += len("<think>")   # 重复开标签: 静默吞掉
                        continue
                    # answer 态出现新 <think> -> 重新进入思考块
                    self._flush(out, run, run_is_think)
                    run = []
                    self.mode = "thinking"
                    run_is_think = True
                    self.label(f"\n{DIM}{ITALIC}thinking...{RESET}\n{DIM}")
                    i += len("<think>")
                    continue
                if t == "close":
                    if self.mode == "thinking":
                        self._flush(out, run, run_is_think)
                        run = []
                        self.mode = "answer"
                        run_is_think = False
                        n = self._fmt_think_len()
                        self.label(f"{RESET}\n{DIM}think done{n}{RESET}\n")
                        i += len("</think>")
                        continue
                    # answer 态的游离 </think>（启发式已切/标签重复输出）:
                    # 静默吞掉, 不得泄漏到正文
                    i += len("</think>")
                    continue
            # 启发式兜底通道 —— 仅 blank_fallback=True（模型无 </think> 标签）时启用。
            # 词表含 </think> 时必须关闭: 解码器会透传标签精确切换,
            # 而空行规则在思考段内空行处提前切到 answer 后, 真 </think> 会泄漏为正文。
            # 思考内部出现空行（哪怕 \n\n\n 整块 token）很常见 —— 实测 Qwen3-int4
            # 在 ~240 字符处吐过 "\n\n\n"; 早切(不可挽回)比晚切(finish 纠正)危害更大。
            if (self.mode == "thinking" and self.blank_fallback
                    and self._think_len > 600):
                if data.startswith("\n\n\n", i):
                    self._flush(out, run, run_is_think)
                    run = []
                    self.mode = "answer"
                    run_is_think = False
                    self.label(f"{RESET}\n{DIM}think done{RESET}\n")
                    i += 3
                    continue
                if data.startswith("\n\n", i):
                    self._flush(out, run, run_is_think)
                    run = []
                    self.mode = "answer"
                    run_is_think = False
                    self.label(f"{RESET}\n{DIM}think done{RESET}\n")
                    i += 2
                    continue
            # thinking 态下, 行尾的单个 "\n" 可能是跨 chunk 分隔的前半 -> 缓冲
            if (self.mode == "thinking" and data[i] == "\n"
                    and i == len(data) - 1 and not self.buf):
                self.buf = data[i:]
                break
            if self.mode != "answer":
                tail = self._partial_tag(data, i)
                if tail:
                    self.buf = data[i:]
                    break
            run.append(data[i])
            if run_is_think:
                self._think_len += 1
            i += 1
        self._flush(out, run, run_is_think)
        return "".join(out)

    def _flush(self, out, run, is_think):
        if not run:
            return
        text = "".join(run)
        if is_think and not self.show_think:
            return                      # 隐藏思考模式: 内容吞掉(长度已另行计数)
        out.append(self._dim(text) if is_think else text)

    def _fmt_think_len(self):
        """think done 行附带思考量（如 ' · 1.4k 字'），隐藏思考时尤其有用。"""
        n = self._think_len
        if n >= 1000:
            return f" · {n / 1000:.1f}k 字"
        if n > 0:
            return f" · {n} 字"
        return ""

    @staticmethod
    def _match_tag(data, i):
        if data.startswith("<think>", i):
            return ("open", None)
        if data.startswith("</think>", i):
            return ("close", None)
        return None

    @staticmethod
    def _partial_tag(data, i):
        """当前位置开头是否是未完成标签的前缀。"""
        for tag in ("<think>", "</think>"):
            for L in range(min(len(tag) - 1, len(data) - i), 1, -1):
                if data[i:i + L] == tag[:L]:
                    return True
        return False

    @staticmethod
    def _dim(text):
        """整段变灰（连续运行合并为一次 ANSI 包裹, 避免逐字开销）。"""
        return f"{DIM}{text}{RESET}"

    def finish(self):
        if self.mode == "thinking":
            self.label(f"{RESET}\n{DIM}think done{RESET}\n")
            self.mode = "answer"


# --------------------------------------------------------------------------
# Markdown -> ANSI（逐行渲染, 流式友好）
# --------------------------------------------------------------------------

_MD_PATTERNS = [
    (re.compile(r"`([^`]+)`"), f"{CYAN}`\\1`{RESET}"),                    # 行内码
    (re.compile(r"\*\*([^*]+)\*\*"), f"{BOLD}\\1{RESET}"),                # 粗体
    (re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)"), f"{ITALIC}\\1{RESET}"),   # 斜体
]


def render_inline(text: str) -> str:
    for pat, repl in _MD_PATTERNS:
        text = pat.sub(repl, text)
    return text


class LiveMarkdownStream:
    """逐字符流式 Markdown 渲染（完整行内样式）。

    策略 = 标记延迟闭合缓冲:
      - 纯文本逐字即出（不牺牲流式感）
      - 遇到行内开标记（** / ` / [）才开始缓冲, 闭合标记一到立即整段着色输出
      - 行尾仍未闭合 -> 原样吐出（含标记本身）, 绝不吞内容
    结构样式: 代码块青色 / 标题着色 / 嵌套列表 • / 有序号染色 / 引用条。
    """

    _SPAN_CAP = 400            # 样式段缓冲上限(防游离 '[' 卡流)
    _HEAD_CAP = 24             # 行首结构判定上限
    _OPEN = {"bold": "**", "italic": "*", "code": "`", "link": "["}

    def __init__(self):
        self.in_code = False
        self._fence = ""       # 代码态: 当行行首(检测闭合围栏)
        self._cline = []       # 代码态: 当行字符(裸, 出行时统一着色)
        self._head = ""        # 行首结构前缀(未定)
        self._head_done = False  # 行首是否已定(进入行内态); 首行也要走结构态
        self._line_style = False  # 行级样式(标题)已开启, 行尾须补 RESET
        self._hold = ""        # 行内挂起(单个 '*', 可能是闭标记的前半)
        self._span = None      # (kind, buf) 已打开的样式段
        self._wbuf = []
        self._ansi_buf = ""    # 跨 chunk 的不完整 ANSI 残片

    # ---- 基础 ----

    def _emit(self, s):
        self._wbuf.append(s)

    def _flush_writes(self):
        if self._wbuf:
            sys.stdout.write("".join(self._wbuf))
            sys.stdout.flush()
            self._wbuf = []

    def _newline(self):
        self._head = ""
        self._head_done = False

    def _eol(self):
        """行结束: 补闭行级样式 + 换行 + 重置。"""
        if self._line_style:
            self._emit(RESET)
            self._line_style = False
        self._emit("\n")
        self._newline()

    # ---- 对外 ----

    def feed(self, text: str):
        # 清洗模型输出里混入的 ANSI（不渲染 ANSI 的终端会显示成 "2m" 残片）
        if text:
            text = strip_ansi(self._ansi_buf + text)
            text, self._ansi_buf = _ansi_split_tail(text)
        for ch in text:
            if self.in_code:
                self._feed_code(ch)
            elif not self._head_done:
                self._feed_head(ch)
            else:
                self._feed_inline(ch)
        self._flush_writes()

    def flush(self):
        if self._fence:
            self._emit(self._fence)
            self._fence = ""
        if self._cline:
            self._emit(f"{CYAN}{''.join(self._cline)}{RESET}")
            self._cline = []
        if self._head:
            self._emit(self._head)
            self._head = ""
        self._abort_span(hard_newline=False)
        if self._hold:
            self._emit(self._hold)
            self._hold = ""
        if self._line_style:
            self._emit(RESET)
            self._line_style = False
        if self.in_code:
            self._emit(RESET)
            self.in_code = False
        self._head_done = True
        self._flush_writes()

    # ---- 代码块态 ----

    def _feed_code(self, ch):
        if ch == "\n":
            line = self._fence + "".join(self._cline)
            self._fence, self._cline = "", []
            if line.lstrip().startswith("```"):
                self.in_code = False
                self._emit(f"{RESET}{DIM}```{RESET}\n")
            else:
                self._emit(f"{CYAN}{line}{RESET}\n")
            return
        # 行首最多攒 3 个反引号判断是否闭合围栏
        if not self._cline and len(self._fence) < 3:
            pre = self._fence + ch
            if pre == "`" * len(pre):
                self._fence = pre
                return
        self._cline.append(ch)

    # ---- 行首结构态 ----

    def _feed_head(self, ch):
        if ch == "\n":
            self._emit(self._head + "\n")
            self._head = ""
            return
        h = self._head + ch
        # 前缀去掉"结构字符"后非空 -> 不可能再成为结构行, 原样转行内
        if h.lstrip(" #-*>`0123456789.") != "":
            self._head = h
            self._to_inline()
            return
        self._head = h
        hs = h.lstrip(" ")
        indent = h[:len(h) - len(hs)]
        # 围栏开启
        if hs.startswith("```"):
            self.in_code = True
            self._emit(f"{DIM}```{hs[3:]}{RESET}")
            self._head = ""
            self._head_done = True
            return
        # 标题: 先数 '#' (hs 全是 # 时继续等下一个字符)
        if hs and set(hs) == {"#"}:
            if len(hs) > 3:
                self._to_inline()
            return
        if hs.startswith("#"):
            k = len(hs) - len(hs.lstrip("#"))
            if 1 <= k <= 3 and hs[k] == " ":
                style = {1: f"{BOLD}{YELLOW}", 2: f"{BOLD}{YELLOW}",
                         3: f"{BOLD}{MAGENTA}"}[k]
                self._emit(style)
                self._line_style = True
                self._head = ""
                self._to_inline_raw(hs[k + 1:])
            else:
                self._to_inline()
            return
        # 引用
        if hs == ">":
            return                      # 等空格确认
        if hs.startswith("> "):
            self._emit(f"{MAGENTA}▌{RESET} ")
            self._head = ""
            self._to_inline_raw(hs[2:])
            return
        # 无序(嵌套)列表
        if hs in ("-", "*"):
            return                      # 等空格确认
        if hs[:2] in ("- ", "* "):
            self._emit(f"{indent}{GREEN}•{RESET} ")
            self._head = ""
            self._to_inline_raw(hs[2:])
            return
        # 有序列表: "数字." 之后跟空格才算
        core = hs.rstrip(" ")
        if core and core[-1] == "." and core[:-1].isdigit():
            if len(core) == len(hs):
                return                  # 尚无空格, 继续等
            num, rest = hs.split(" ", 1)
            self._emit(f"{indent}{GREEN}{num}{RESET} ")
            self._head = ""
            self._to_inline_raw(rest)
            return
        if len(h) >= self._HEAD_CAP:
            self._to_inline()

    def _to_inline(self):
        if self._head:
            self._emit(self._head)
        self._head = ""
        self._head_done = True

    def _to_inline_raw(self, text):
        """结构已输出, 余下文本转入行内态。"""
        self._head_done = True
        for c in text:
            self._feed_inline(c)

    # ---- 行内态: 标记延迟闭合 ----

    def _feed_inline(self, ch):
        # 1) 处理挂起的 '*'
        if self._hold == "*":
            self._hold = ""
            kind = self._span[0] if self._span else None
            if kind in ("bold", "italic"):
                if ch == "*":
                    if kind == "bold":
                        self._emit(f"{BOLD}{self._span[1]}{RESET}")
                    else:
                        self._emit(f"{ITALIC}{self._span[1]}{RESET}")
                    self._span = None
                    return
                if ch == "\n":
                    self._abort_span(hard_newline=True, extra="*")
                    return
                self._span = (kind, self._span[1] + "*" + ch)
                return
            # 无 span: "*" 后
            if ch == "*":
                self._span = ("bold", "")
                return
            if ch == "\n":
                self._emit("*")
                self._eol()
                return
            if ch == " ":
                self._emit("* ")
                return
            self._span = ("italic", ch)
            return
        # 2) 已打开的样式段
        if self._span is not None:
            kind, buf = self._span
            if kind == "link":
                if ch == ")":
                    self._emit_link(buf + ")")
                    self._span = None
                    return
            if ch == "*" and kind == "italic":
                # 斜体: 单星即闭合(双星情形在自由态已走 bold)
                self._emit(f"{ITALIC}{buf}{RESET}")
                self._span = None
                return
            if ch == "*" and kind == "bold":
                self._hold = "*"    # 需要第二个星确认闭合
                return
            if ch == "`" and kind == "code":
                self._emit(f"{CYAN}`{buf}`{RESET}")
                self._span = None
                return
            if ch == "\n":
                self._abort_span(hard_newline=True)
                return
            nb = buf + ch
            if len(nb) >= self._SPAN_CAP:
                self._emit(self._OPEN[kind] + nb)
                self._span = None
                return
            self._span = (kind, nb)
            return
        # 3) 自由态
        if ch == "*":
            self._hold = "*"
        elif ch == "`":
            self._span = ("code", "")
        elif ch == "[":
            self._span = ("link", "[")
        else:
            if ch == "\n":
                self._eol()
            else:
                self._emit(ch)

    def _abort_span(self, hard_newline, extra=""):
        """行尾/溢出: 未闭合的样式段原样吐出(含开标记), 不吞内容。"""
        if self._span is None:
            if hard_newline:
                self._eol()
            return
        kind, buf = self._span
        self._emit(self._OPEN[kind] + buf + extra)
        self._span = None
        if hard_newline:
            self._eol()

    def _emit_link(self, raw):
        m = re.match(r"^\[([^\]]*)\]\(([^)]*)\)$", raw)
        if m:
            self._emit(f"{UNDERLINE}{m.group(1)}{RESET}{DIM}({m.group(2)}){RESET}")
        else:
            self._emit(raw)


class MarkdownStream:
    """流式 Markdown 渲染器: 逐行吃入, 渲染后打印。

    代码块聚合后整体青色输出; 其它行即时渲染。
    """

    def __init__(self):
        self.in_code = False
        self.line_buf = ""

    def feed_line(self, line: str):
        """输入一行（含 \\n）, 打印渲染结果。"""
        if line.strip().startswith("```"):
            if not self.in_code:
                self.in_code = True
                print(f"{DIM}```{line.strip()[3:]}{RESET}")
            else:
                self.in_code = False
                print(f"{DIM}```{RESET}")
            return
        if self.in_code:
            print(f"{CYAN}{line.rstrip()}{RESET}")
            return
        s = line.rstrip("\n")
        if s.startswith("# "):
            print(f"{BOLD}{YELLOW}## {s[2:]}{RESET}")
        elif s.startswith("## "):
            print(f"{BOLD}{YELLOW}# {s[3:]}{RESET}")
        elif s.startswith("### "):
            print(f"{BOLD}{MAGENTA}# {s[4:]}{RESET}")
        elif re.match(r"^\s*[-*] ", s):
            m = re.match(r"^(\s*)[-*] (.*)$", s)
            print(f"{m.group(1)}{GREEN}•{RESET} {render_inline(m.group(2))}")
        elif re.match(r"^\s*\d+\. ", s):
            m = re.match(r"^(\s*)(\d+)\. (.*)$", s)
            print(f"{m.group(1)}{GREEN}{m.group(2)}.{RESET} "
                  f"{render_inline(m.group(3))}")
        elif s.strip() == "":
            print()
        else:
            print(render_inline(s))

    def feed_text(self, text: str):
        """任意文本增量: 按 \\n 分行喂给 feed_line。"""
        self.line_buf += text
        while "\n" in self.line_buf:
            line, self.line_buf = self.line_buf.split("\n", 1)
            self.feed_line(line + "\n")

    def flush(self):
        if self.line_buf:
            if self.in_code:
                print(f"{CYAN}{self.line_buf}{RESET}")
            else:
                print(render_inline(self.line_buf))
            self.line_buf = ""
