"""
acorn.jinja — 零依赖的 Jinja2 子集渲染器（chat template 专用）
============================================================
为什么需要: 官方模型的对话模板在 `tokenizer_config.json` 的
`chat_template` 字段里, 是 **Jinja2** 模板。不用它 = 每个家族的模板
都得手写维护, 必然对不上(Qwen 缺 <|im_start|>, Llama-3 格式不对…)。

但 HuggingFace 的 `apply_chat_template` 依赖 jinja2, 而 Acorn 承诺零依赖。
所以这里实现一个**够用的子集**:

  语句   {% if %}{% elif %}{% else %}{% endif %}
         {% for x in y %}{% endfor %}(支持 loop.index0/index/last)
         {% set x = expr %}
         {% raise_exception('...') %}
         {% generation %}{% endgeneration %}   (忽略)
  表达式 {{ ... }}  + 过滤器 `|`  + `is defined/mapping/iterable/none`
  空白控制 {{- -}} {%- -%}  + trim_blocks + lstrip_blocks
         (HF 的 apply_chat_template 就是用这两个开关)

渲染方式是"编译成 Python 源码再 exec"—— 和 Jinja2 自己一个路子,
但没有沙箱: 模板来自本地 tokenizer_config.json(用户自己的模型)。
"""
from __future__ import annotations

import json
import re

__all__ = ["render_chat_template", "TemplateError", "compile_template"]


class TemplateError(Exception):
    """模板渲染失败(语法不支持 / 模板自己抛异常)。"""


# --------------------------------------------------------------------------
# 未定义变量: jinja 里未定义变量是"假值", 不是 NameError
# --------------------------------------------------------------------------

class _Undefined:
    """jinja 的 undefined: 布尔为假, 打印为空, 任意属性还是 undefined。"""

    __slots__ = ()

    def __bool__(self):
        return False

    def __str__(self):
        return ""

    def __repr__(self):
        return "Undefined"

    def __len__(self):
        return 0

    def __iter__(self):
        return iter(())

    def __getattr__(self, name):
        return _Undefined()

    def __getitem__(self, key):
        return _Undefined()

    def __call__(self, *a, **k):
        return _Undefined()


UNDEFINED = _Undefined()


class _Msg(dict):
    """消息字典: 同时支持 message['role'] 与 message.role。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)


# --------------------------------------------------------------------------
# 过滤器
# --------------------------------------------------------------------------

def _f_trim(x, chars=None):
    return x.strip(chars) if isinstance(x, str) else x


def _f_length(x):
    try:
        return len(x)
    except TypeError:
        return 0


def _f_upper(x):
    return x.upper() if isinstance(x, str) else x


def _f_lower(x):
    return x.lower() if isinstance(x, str) else x


def _f_title(x):
    return x.title() if isinstance(x, str) else x


def _f_capitalize(x):
    return x.capitalize() if isinstance(x, str) else x


def _f_default(x, default="", boolean=False):
    if isinstance(x, _Undefined):
        return default
    if boolean and not x:
        return default
    return x


def _f_tojson(x, indent=None, sort_keys=False):
    if isinstance(x, _Undefined):
        x = None
    return json.dumps(x, ensure_ascii=False, indent=indent,
                      sort_keys=sort_keys, default=str)


def _f_str(x):
    return str(x)


def _f_list(x):
    return list(x) if not isinstance(x, _Undefined) else []


def _f_int(x, default=0):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _f_bool(x):
    return bool(x)


def _f_replace(x, old, new, count=None):
    if not isinstance(x, str):
        return x
    return x.replace(old, new) if count is None else x.replace(old, new, count)


def _f_join(x, sep=""):
    if isinstance(x, _Undefined):
        return ""
    if isinstance(x, str):
        return x
    try:
        return sep.join(str(i) for i in x)
    except TypeError:
        return ""


def _f_first(x):
    try:
        return list(x)[0]
    except (TypeError, IndexError):
        return UNDEFINED


def _f_last(x):
    try:
        return list(x)[-1]
    except (TypeError, IndexError):
        return UNDEFINED


def _f_indent(x, width=4, first=False, blank=False):
    if not isinstance(x, str):
        return x
    pad = " " * width
    lines = x.split("\n")
    out = []
    for i, ln in enumerate(lines):
        if i == 0 and not first:
            out.append(ln)
        elif not ln.strip() and not blank:
            out.append(ln)
        else:
            out.append(pad + ln)
    return "\n".join(out)


def _f_abs(x):
    try:
        return abs(x)
    except TypeError:
        return x


def _f_round(x, precision=0, method="common"):
    try:
        if method == "ceil":
            import math
            return math.ceil(x * 10 ** precision) / 10 ** precision
        return round(x, precision)
    except (TypeError, ValueError):
        return x


def _f_reverse(x):
    if isinstance(x, str):
        return x[::-1]
    try:
        return list(reversed(list(x)))
    except TypeError:
        return x


def _f_safe(x):
    return x


def _f_escape(x):
    if not isinstance(x, str):
        return x
    return (x.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&#39;"))


def _f_strip(x, chars=None):
    return _f_trim(x, chars)


def _f_count(x):
    return _f_length(x)


FILTERS = {
    "trim": _f_trim, "length": _f_length, "upper": _f_upper, "lower": _f_lower,
    "title": _f_title, "capitalize": _f_capitalize, "default": _f_default,
    "tojson": _f_tojson, "string": _f_str, "list": _f_list, "int": _f_int,
    "bool": _f_bool, "replace": _f_replace, "join": _f_join, "first": _f_first,
    "last": _f_last, "indent": _f_indent, "abs": _f_abs, "round": _f_round,
    "reverse": _f_reverse, "safe": _f_safe, "escape": _f_escape,
    "strip": _f_strip, "count": _f_count,
}


# --------------------------------------------------------------------------
# 表达式翻译
# --------------------------------------------------------------------------

def _split_top(s: str, sep: str):
    """按顶层分隔符切分(引号/括号内不算)。"""
    parts, cur = [], ""
    depth = 0
    quote = None
    i = 0
    while i < len(s):
        ch = s[i]
        if quote:
            cur += ch
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            cur += ch
            i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(cur)
            cur = ""
            i += 1
            continue
        cur += ch
        i += 1
    parts.append(cur)
    return parts


def _split_args(s: str):
    """切分参数列表(按顶层逗号)。"""
    return _split_top(s, ",")


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def _is_defined(x):
    return not isinstance(x, _Undefined)


def _is_mapping(x):
    return isinstance(x, dict)


def _is_iterable(x):
    return hasattr(x, "__iter__")


def _translate_is_tests(expr: str) -> str:
    """把 jinja 的 `is` 测试翻译成 Python。

      X is defined      -> _is_defined(X)
      X is not defined  -> not _is_defined(X)
      X is mapping      -> _is_mapping(X)
      X is iterable     -> _is_iterable(X)
      X is none         -> X is None
      X is not none     -> X is not None
    """
    # 先处理 "not defined" / "not none"(长的优先)
    expr = re.sub(r"([A-Za-z_][A-Za-z0-9_.]*)\s+is\s+not\s+defined",
                  r"(not _is_defined(\1))", expr)
    expr = re.sub(r"([A-Za-z_][A-Za-z0-9_.]*)\s+is\s+defined",
                  r"_is_defined(\1)", expr)
    expr = re.sub(r"([A-Za-z_][A-Za-z0-9_.]*)\s+is\s+not\s+none",
                  r"(\1 is not None)", expr)
    expr = re.sub(r"([A-Za-z_][A-Za-z0-9_.]*)\s+is\s+none",
                  r"(\1 is None)", expr)
    expr = re.sub(r"([A-Za-z_][A-Za-z0-9_.]*)\s+is\s+mapping",
                  r"_is_mapping(\1)", expr)
    expr = re.sub(r"([A-Za-z_][A-Za-z0-9_.]*)\s+is\s+iterable",
                  r"_is_iterable(\1)", expr)
    return expr


def _replace_literals(expr: str) -> str:
    """jinja 的 true/false/none -> Python 字面量(引号内不动)。"""
    out = []
    quote = None
    i = 0
    while i < len(expr):
        ch = expr[i]
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            out.append(ch)
            i += 1
            continue
        if expr.startswith("true", i) and not (i + 4 < len(expr)
                                               and expr[i + 4].isalnum()):
            out.append("True")
            i += 4
            continue
        if expr.startswith("false", i) and not (i + 5 < len(expr)
                                                and expr[i + 5].isalnum()):
            out.append("False")
            i += 5
            continue
        if expr.startswith("none", i) and not (i + 4 < len(expr)
                                               and expr[i + 4].isalnum()):
            out.append("None")
            i += 4
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _apply_filter(base: str, spec: str) -> str:
    spec = spec.strip()
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?$", spec, re.S)
    if not m:
        raise TemplateError(f"无法解析的过滤器: {spec!r}")
    name, raw_args = m.group(1), m.group(2)
    fn = FILTERS.get(name)
    if fn is None:
        raise TemplateError(f"不支持的过滤器: {name}")
    if raw_args is None:
        return f"{fn.__name__}({base})"
    args = []
    for a in _split_args(raw_args):
        a = a.strip()
        if not a:
            continue
        if "=" in a and not a.split("=", 1)[0].strip().startswith(("'", '"')):
            k, v = a.split("=", 1)
            args.append(f"{k.strip()}={_expr_to_py(v)}")
        else:
            args.append(_expr_to_py(a))
    return f"{fn.__name__}({base}, {', '.join(args)})"


_ATOM_RE = re.compile(r"""
    (?:
        [A-Za-z_][A-Za-z0-9_]*          # 标识符
      | '(?:[^'\\]|\\.)*'                # 单引号字符串
      | "(?:[^"\\]|\\.)*"                # 双引号字符串
      | \d+(?:\.\d+)?                   # 数字
    )
    (?:\s*\.\s*[A-Za-z_][A-Za-z0-9_]*)*  # .attr 链
    (?:\s*\[[^\[\]]*\])*                # [idx] 链
    (?:\s*\([^()]*\))?                  # (args)
""", re.X)


def _split_last_atom(s: str):
    """把字符串末尾的"一个原子"切下来。

    原子 = 标识符 / 属性链 / 下标链 / 括号表达式 / 字符串字面量。
    返回 (原子, 剩余前缀)。

    必须把 `messages[0]['content']` 整体当成一个原子 —— 否则过滤器
    会被套到错误的片段上(曾经生成 messages[0]_f_trim(['content']))。
    """
    s = s.rstrip()
    if not s:
        return "", ""
    last = None
    for m in _ATOM_RE.finditer(s):
        last = m
    if last is None:
        return "", ""
    return last.group(0), s[:last.start()]


def _extract_filter_spec(text: str) -> str:
    """从管道右侧取出"过滤器部分"(名字 + 可选括号参数)。

    `trim + 'x'` 里的过滤器只是 `trim`, 后面的 `+ 'x'` 是另一个拼接项。
    """
    m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)", text)
    if not m:
        raise TemplateError(f"无法解析的过滤器: {text!r}")
    end = m.end()
    j = end
    while j < len(text) and text[j] in " \t":
        j += 1
    if j < len(text) and text[j] == "(":
        depth = 0
        k = j
        while k < len(text):
            if text[k] == "(":
                depth += 1
            elif text[k] == ")":
                depth -= 1
                if depth == 0:
                    return text[:k + 1]
            k += 1
        raise TemplateError(f"过滤器参数括号没闭合: {text!r}")
    return text[:end]


def _apply_filters(s: str) -> str:
    """按 jinja 语义应用过滤器。

    关键: 过滤器的优先级比 '+' 高, 且只作用于**紧邻的左原子** ——
    `a + b | trim + c` = `a + (b | trim) + c`（不是 `(a+b) | trim + c`）。
    """
    s = s.strip()
    guard = 0
    while True:
        guard += 1
        if guard > 64:
            raise TemplateError("过滤器嵌套过深")
        idx = _find_top_pipe(s)
        if idx < 0:
            return s
        left = s[:idx]
        tail = s[idx + 1:]
        spec = _extract_filter_spec(tail)
        after = tail[len(spec):]
        atom, rest = _split_last_atom(left)
        if not atom:
            raise TemplateError(f"过滤器左边没有可作用的表达式: {s!r}")
        s = f"{rest}{_apply_filter(atom, spec)}{after}"


def _find_top_pipe(s: str) -> int:
    """找最顶层的最后一个 '|' 的位置(找不到返回 -1)。"""
    depth = 0
    quote = None
    found = -1
    i = 0
    while i < len(s):
        c = s[i]
        if quote:
            if c == quote:
                quote = None
            i += 1
            continue
        if c in "'\"":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "|" and depth == 0:
            found = i
        i += 1
    return found


def _escape_string_literals(s: str) -> str:
    """把表达式里的字符串字面量转成 Python 的 repr 形式。

    模板里的 '\\n' 在 JSON 里已经变成【真实换行】, 直接拼进 Python 源码
    会语法错误 -> 必须重新 repr。
    """
    out = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c in "'\"":
            q = c
            j = i + 1
            while j < n:
                if s[j] == "\\":
                    j += 2
                    continue
                if s[j] == q:
                    break
                j += 1
            inner = s[i + 1:j]
            out.append(repr(inner))
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _expr_to_py(expr: str) -> str:
    """jinja 表达式 -> Python 表达式(字符串)。"""
    s = expr.strip()
    if not s:
        return "''"
    s = _translate_is_tests(s)
    s = _apply_filters(s)
    s = _replace_literals(s)
    # jinja 的 ~ 是字符串拼接
    s = s.replace("~", "+")
    s = _escape_string_literals(s)
    return s


# --------------------------------------------------------------------------
# 模板编译
# --------------------------------------------------------------------------

_BLOCK_RE = re.compile(r"\{%-?|-?%\}|\{\{-?|-?\}\}")


def compile_template(tpl: str):
    """把模板编译成 Python 源码(内部使用)。

    返回 (源码, set 出来的变量名列表) —— 后者需要在 globals 里预置成
    undefined, 否则模板里 {% if x is defined %} 会 NameError。
    """
    if not isinstance(tpl, str):
        raise TemplateError("模板不是字符串")
    lines = ["def _render():", "    _out = []"]
    buf = []
    stack = []          # ('if'|'for'|'gen', ...)
    indent = 1          # 整体包在函数里 -> 基线缩进 1
    i = 0
    n = len(tpl)
    trim_next = False   # trim_blocks: 块标签后的第一个换行去掉
    pending_lstrip = False   # -%} / -}}: 下一段文本去掉前导空白

    def flush():
        nonlocal buf, trim_next, pending_lstrip
        if not buf:
            trim_next = False
            pending_lstrip = False
            return
        text = "".join(buf)
        buf = []
        if pending_lstrip:
            text = text.lstrip()
            pending_lstrip = False
        if trim_next:
            if text.startswith("\r\n"):
                text = text[2:]
            elif text.startswith("\n"):
                text = text[1:]
            trim_next = False
        if text:
            lines.append("    " * indent + f"_out.append({text!r})")

    def emit(code, ind=None):
        lines.append("    " * (indent if ind is None else ind) + code)

    while i < n:
        j = tpl.find("{", i)
        if j < 0:
            buf.append(tpl[i:])
            break
        if j + 1 >= n or tpl[j + 1] not in "{%#":
            # 不是标签起始 -> 只是普通文本里的一个 '{'
            buf.append(tpl[i:j + 1])
            i = j + 1
            continue
        buf.append(tpl[i:j])
        if tpl[j + 1] == "#":
            # {# 注释 #}: 整段忽略(但空白控制仍生效)
            end = tpl.find("#}", j)
            if end < 0:
                raise TemplateError("模板里 {# 没有闭合")
            body = tpl[j + 2:end]
            if body.startswith("-"):
                text = "".join(buf)
                buf = [text.rstrip()]
            right_trim = body.rstrip().endswith("-")
            flush()
            i = end + 2
            if right_trim:
                pending_lstrip = True
            else:
                trim_next = True
            continue
        if tpl[j + 1] == "{":
            end = tpl.find("}}", j)
            if end < 0:
                raise TemplateError("模板里 {{ 没有闭合")
            body = tpl[j + 2:end]
            # 空白控制
            if body.startswith("-"):
                text = "".join(buf)
                buf = [text.rstrip()]
                body = body[1:]
            body = body.rstrip()
            if body.endswith("-"):
                body = body[:-1]
            flush()
            emit(f"_out.append(_jstr({_expr_to_py(body)}))")
            i = end + 2
            if body.endswith("-"):
                pending_lstrip = True
            continue
        # {% 语句 %}
        end = tpl.find("%}", j)
        if end < 0:
            raise TemplateError("模板里 {% 没有闭合")
        body = tpl[j + 2:end]
        if body.startswith("-"):
            text = "".join(buf)
            buf = [text.rstrip()]
            body = body[1:]
        body = body.rstrip()
        right_trim = body.endswith("-")
        if right_trim:
            body = body[:-1]
        stmt = body.strip()
        # lstrip_blocks: 块标签前若是行首空白则去掉
        text = "".join(buf)
        if text and "\n" not in text and text.strip() == "":
            buf = []
        flush()
        indent = _emit_stmt(stmt, lines, stack, indent, emit)
        i = end + 2
        if right_trim:
            pending_lstrip = True
        else:
            trim_next = True      # trim_blocks
    flush()
    lines.append("    return ''.join(_out)")
    # 模板里的 {% set x = ... %} 在 Python 函数里会变成局部变量 ->
    # 后续 {% if x is defined %} 读它就 UnboundLocalError。
    # 统一声明成 global(作用域是整个渲染函数)。
    assigned = set()
    for ln in lines:
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[^=]", ln)
        if m and m.group(1) not in ("_seq", "_i", "_out"):
            assigned.add(m.group(1))
    if assigned:
        names = ", ".join(sorted(assigned))
        lines.insert(1, f"    global {names}")
    code = "\n".join(lines)
    return code, sorted(assigned)


def _emit_stmt(stmt, lines, stack, indent, emit):
    """处理一条 {% %} 语句。

    stack 里存 [kind, 进入该块之前的 indent]; 返回当前(块内)indent。
    """
    parts = stmt.split(None, 1)
    if not parts:
        return indent
    kw = parts[0]
    rest = parts[1] if len(parts) > 1 else ""

    if kw == "if":
        stack.append(["if", indent])
        emit(f"if { _expr_to_py(rest) }:", indent)
        return indent + 1
    if kw == "elif":
        if not stack or stack[-1][0] != "if":
            raise TemplateError("elif 没有对应的 if")
        emit(f"elif { _expr_to_py(rest) }:", stack[-1][1])
        return stack[-1][1] + 1
    if kw == "else":
        if not stack or stack[-1][0] != "if":
            raise TemplateError("else 没有对应的 if")
        emit("else:", stack[-1][1])
        return stack[-1][1] + 1
    if kw == "endif":
        if not stack or stack[-1][0] != "if":
            raise TemplateError("endif 没有对应的 if")
        return stack.pop()[1]
    if kw == "for":
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(.+)$", rest, re.S)
        if not m:
            raise TemplateError(f"无法解析的 for: {rest!r}")
        var, seq = m.group(1), _expr_to_py(m.group(2))
        stack.append(["for", indent])
        emit(f"_seq = {seq}", indent)
        emit(f"for _i, {var} in enumerate(_seq):", indent)
        body = indent + 1
        emit("loop = _Loop()", body)
        emit("loop.index0 = _i", body)
        emit("loop.index = _i + 1", body)
        emit("loop.first = (_i == 0)", body)
        emit("loop.last = (_i == len(_seq) - 1)", body)
        emit("loop.length = (len(_seq) if hasattr(_seq, '__len__') else 0)", body)
        emit("loop.revindex = (len(_seq) - _i if hasattr(_seq, '__len__') else 0)", body)
        emit("loop.revindex0 = (len(_seq) - _i - 1 if hasattr(_seq, '__len__') else 0)", body)
        return body
    if kw == "endfor":
        if not stack or stack[-1][0] != "for":
            raise TemplateError("endfor 没有对应的 for")
        emit("pass", stack[-1][1] + 1)
        return stack.pop()[1]
    if kw == "set":
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", rest, re.S)
        if not m:
            raise TemplateError(f"无法解析的 set: {rest!r}")
        emit(f"{m.group(1)} = { _expr_to_py(m.group(2)) }")
        return indent
    if kw == "raise_exception":
        emit(f"_raise_exception({rest})")
        return indent
    if kw in ("generation", "endgeneration", "macro", "endmacro", "call",
              "endcall", "filter", "endfilter", "block", "endblock"):
        if kw in ("generation", "macro", "call", "filter", "block"):
            stack.append(["gen", indent])
            emit("pass")
            return indent + 1
        if stack and stack[-1][0] == "gen":
            stack.pop()
        emit("pass")
        return indent
    raise TemplateError(f"不支持的语句: {kw}")


class _Loop:
    """jinja 的 loop 变量(简化: index/index0/last/length)。"""

    def __init__(self):
        self.index0 = 0
        self.index = 1
        self.last = False
        self.length = 1
        self.first = True
        self.revindex = 1
        self.revindex0 = 0


# --------------------------------------------------------------------------
# 渲染入口
# --------------------------------------------------------------------------

class _Globals(dict):
    """exec 用的 globals: 未定义的变量取 jinja 语义(假值, 不是 NameError)。"""

    def __missing__(self, key):
        return UNDEFINED


def _raise_exception(msg):
    raise TemplateError(str(msg))


def _jstr(v):
    """jinja 的输出规则: None 输出空串, 其余转字符串。"""
    if v is None:
        return ""
    if isinstance(v, _Undefined):
        return ""
    return str(v)


def _make_globals(extra=None):
    g = {
        "_is_defined": _is_defined,
        "_is_mapping": _is_mapping,
        "_is_iterable": _is_iterable,
        "_raise_exception": _raise_exception,
        # 模板里写的是 {{ raise_exception('...') }}(Gemma 官方模板就这么写)
        "raise_exception": _raise_exception,
        "_jstr": _jstr,
        "_Undefined": _Undefined,
        "_Loop": _Loop,
        "range": range,
        "dict": dict,
        "list": list,
        "len": len,
        "enumerate": enumerate,
        "strftime_now": lambda fmt: "26 Jul 2024",
        "namespace": lambda **kw: dict(kw),
    }
    for k, v in FILTERS.items():
        g["_f_" + k] = v
    if extra:
        g.update(extra)
    return g


def render_chat_template(template: str, messages=None, add_generation_prompt=True,
                         bos_token: str = "", eos_token: str = "", **extra):
    """渲染 chat template。

    messages: [{"role": "user", "content": "..."}, ...]
    返回: 渲染后的文本
    """
    if not template:
        raise TemplateError("空模板")
    msgs = []
    for m in (messages or []):
        if isinstance(m, dict):
            msgs.append(_Msg({k: v for k, v in m.items()}))
        else:
            msgs.append(m)
    ctx = {
        "messages": msgs,
        "add_generation_prompt": bool(add_generation_prompt),
        "bos_token": bos_token,
        "eos_token": eos_token,
        # jinja 里未定义变量是假值, 不是 NameError
        "tools": UNDEFINED,
        "custom_tools": UNDEFINED,
        "tools_in_user_message": UNDEFINED,
        "date_string": UNDEFINED,
        "doc_string": UNDEFINED,
        "first_user_message": (msgs[0].get("content", "") if msgs else ""),
        "system_message": (msgs[0].get("content", "")
                           if msgs and msgs[0].get("role") == "system" else ""),
    }
    ctx.update(extra or {})
    code, assigned = compile_template(template)
    g = _Globals(_make_globals(ctx))
    # set 出来的变量先占位成 undefined: 模板里 {% if x is defined %} 要能问
    for name in assigned:
        g.setdefault(name, UNDEFINED)
    try:
        exec(compile(code, "<chat_template>", "exec"), g)
        out = g["_render"]()
    except TemplateError:
        raise
    except Exception as e:
        raise TemplateError(f"模板渲染失败: {type(e).__name__}: {e}") from e
    return out if isinstance(out, str) else ""
