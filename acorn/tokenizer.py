"""
acorn.tokenizer — 字节级 BPE + SentencePiece 双风格分词器（零依赖）
==========================================================
支持 HuggingFace `tokenizer.json`，覆盖两大类分词格式：

  A. **GPT-2 字节级 BPE**（Llama-3 / Qwen2 / Qwen3 / Mistral …）
     - GPT-2 风格 byte-level 映射（bytes_to_unicode）
     - BPE 合并（从 tokenizer.json 的 model.merges 读入，按 rank 贪心合并）
     - pre-tokenizer 正则：从 tokenizer.json 提取并翻译成 Python re 兼容写法
       （\\p{L} -> [^\\W\\d_]，剥离 possessive 量词 ?+ / ++）

  B. **SentencePiece 风格**（Gemma-1/2/3 / T5 / 原生 SP 系）
     - 空格 -> "▁"(U+2581)，不是 GPT-2 的 "Ġ"
     - 未登录字符走 **byte fallback**（`<0xXX>`），不是 GPT-2 的 256 字节映射
     - 解码时 "▁" 还原成空格 + byte fallback 逆映射
     - HF 的 SP 模型也被转成 BPE（model.type=BPE + byte_fallback=true），
       所以仍然是"合并表 + 贪心合并"，只是字母表与兜底规则不同。

两种风格**自动识别**（看 decoder/normalizer/byte_fallback），调用方无需关心。

不依赖 `tokenizers` / `regex` / `transformers` 任何一个包。
"""
from __future__ import annotations

import json
import re
import unicodedata

# SentencePiece 的空格标记（U+2581 LOWER ONE EIGHTH BLOCK）
SP_SPACE = "▁"


def bytes_to_unicode():
    """GPT-2 byte-level 映射: 可打印字节保持原样, 其余映射到 Unicode 区间。"""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_ENCODER = bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# GPT-2 预分词正则（Python re 原生支持，作为兜底）
GPT2_SPLIT_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def _translate_pattern(pat: str) -> str:
    """把 HF/tiktoken 正则翻译成 Python re 兼容形式。"""
    # 具体的先替换（Lu/Ll/Number 在 L/Number 之前）
    repl = [
        (r"\p{Lu}", r"[^\W\d_]"),
        (r"\p{Ll}", r"[^\W\d_]"),
        (r"\p{L}", r"[^\W\d_]"),
        (r"\p{N}", r"\d"),
        (r"\p{M}", r""),
    ]
    for a, b in repl:
        pat = pat.replace(a, b)
    # Python re 不支持 possessive 量词
    pat = pat.replace("?+", "?").replace("++", "+").replace("*+", "*")
    return pat


def _piece_bytes(tok, piece: str) -> bytes:
    """token 文本 -> 原始字节。

    优先用分词器自己的 piece_bytes（SentencePiece 风格需要反解 byte
    fallback），老式只带 .decoder 的对象退回 GPT-2 byte-level 解法。
    """
    fn = getattr(tok, "piece_bytes", None)
    if fn is not None:
        return fn(piece)
    out = bytearray()
    for ch in piece:
        b = _BYTE_DECODER.get(ch)
        out.append(b if b is not None else ord(ch) & 0xFF)
    return bytes(out)


class ByteStreamDecoder:
    """跨 token 的 UTF-8 增量解码（修复流式输出把多字节字符劈成 "" 的问题）。

    passthrough: 白名单内的 special token（如 "</think>"）以文本形式按序透传。
    背景: special token 不在普通 vocab 里, 原实现会把它整个丢弃 ——
    Qwen3 的 </think> 因此从文本流中消失, 下游只能靠空行猜思考边界（曾致误切）。
    """

    def __init__(self, tok, passthrough=()):
        import codecs
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.tok = tok
        sp = getattr(tok, "special", None) or {}
        self._passthrough = {sp[t]: t for t in passthrough if t in sp}

    def feed(self, ids) -> str:
        raw = bytearray()
        for i in ids:
            i = int(i)
            if i in self._passthrough:
                # 标签以 UTF-8 字节并入同一字节流 —— 顺序天然保持,
                # 且不打断增量解码器对跨 token 多字节字符的缓冲。
                # (白名单标签均为 ASCII, 无边界问题)
                raw.extend(self._passthrough[i].encode("utf-8"))
                continue
            piece = self.tok.decoder.get(i)
            if not piece:
                continue
            raw.extend(_piece_bytes(self.tok, piece))
        return self._dec.decode(bytes(raw))

    def flush(self) -> str:
        """收尾: 冲掉可能残留的半个多字节字符(以 U+FFFD 替换)。"""
        try:
            return self._dec.decode(b"", final=True)
        except Exception:
            return ""


class BPETokenizer:
    """字节级 BPE 分词器。"""

    def __init__(self, vocab, merges, pattern=None, special_tokens=None):
        self.vocab = vocab                     # token(str) -> id
        self.decoder = {v: k for k, v in vocab.items()}
        self.special = special_tokens or {}    # token(str) -> id
        self._pattern = pattern or GPT2_SPLIT_PATTERN
        try:
            self._regex = re.compile(self._pattern)
        except re.error:
            self._pattern = GPT2_SPLIT_PATTERN
            self._regex = re.compile(self._pattern)
        # merges: list of (a, b) -> rank
        self.ranks = {}
        for i, m in enumerate(merges):
            if isinstance(m, str):
                parts = m.split(" ")
                if len(parts) != 2:
                    continue
                pair = (parts[0], parts[1])
            else:
                pair = (m[0], m[1])
            self.ranks[pair] = i

    # ------------------------------------------------------------------

    def _bpe(self, token: str):
        """对单个 pre-token 做 BPE 合并。"""
        if len(token) == 1:
            return [token]
        word = list(token)
        while len(word) > 1:
            best = None
            best_rank = None
            for i in range(len(word) - 1):
                r = self.ranks.get((word[i], word[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best = i
            if best is None:
                break
            word[best:best + 2] = [word[best] + word[best + 1]]
        return word

    def encode(self, text: str, allow_special: bool = False):
        """文本 -> token id 列表。"""
        ids = []
        # 特殊 token 优先（原文匹配）
        if allow_special and self.special:
            pattern = "(" + "|".join(re.escape(t) for t in
                                     sorted(self.special, key=len, reverse=True)) + ")"
            for piece in re.split(pattern, text):
                if not piece:
                    continue
                if piece in self.special:
                    ids.append(self.special[piece])
                    continue
                ids.extend(self._encode_plain(piece))
            return ids
        return self._encode_plain(text)

    def _encode_plain(self, text: str):
        ids = []
        for chunk in self._regex.findall(text):
            if not chunk:
                continue
            # byte-level 编码
            mapped = "".join(_BYTE_ENCODER[b] for b in chunk.encode("utf-8"))
            for piece in self._bpe(mapped):
                tid = self.vocab.get(piece)
                if tid is None:
                    # 兜底: 逐字节
                    for ch in piece:
                        tid = self.vocab.get(ch)
                        if tid is None:
                            tid = self.vocab.get(_BYTE_ENCODER.get(ord(ch), ch))
                        if tid is not None:
                            ids.append(tid)
                else:
                    ids.append(tid)
        return ids

    def decode(self, ids):
        """token id -> 文本。"""
        pieces = []
        for i in ids:
            tok = self.decoder.get(int(i))
            if tok is None:
                continue
            pieces.append(tok)
        text = "".join(pieces)
        # byte-level 反解码
        raw = bytearray()
        for ch in text:
            b = _BYTE_DECODER.get(ch)
            raw.append(b if b is not None else ord(ch) & 0xFF)
        return raw.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------

    def piece_bytes(self, piece: str) -> bytes:
        """token 文本 -> 原始字节（GPT-2 byte-level 反解）。"""
        out = bytearray()
        for ch in piece:
            b = _BYTE_DECODER.get(ch)
            out.append(b if b is not None else ord(ch) & 0xFF)
        return bytes(out)

    @classmethod
    def from_file(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict):
        """从已解析的 tokenizer.json 字典构造(.acorn v2 内嵌 token 用)。"""
        model = data.get("model", {})
        vocab = model.get("vocab", {})
        merges = model.get("merges", [])
        # 预分词正则: 从 pre_tokenizer 链中提取 Split 的 Regex
        pattern = _extract_pattern(data.get("pre_tokenizer"))
        special = {}
        for t in data.get("added_tokens", []) or []:
            if isinstance(t, dict) and t.get("content") is not None:
                special[t["content"]] = t.get("id")
        return cls(vocab, merges, pattern, special)


# ==========================================================================
# SentencePiece 风格（Gemma / T5 / 原生 SP 系）
# ==========================================================================

def _compile_normalizer(spec):
    """把 HF normalizer 配置编译成一个 str -> str 的函数。

    支持: Sequence / Replace(String|Regex) / NFC|NFKC|NFD|NFKD /
          Lowercase / Uppercase / Strip / Prepend / Append
    """
    if not spec:
        return None
    items = spec if isinstance(spec, list) else [spec]
    fns = []
    for it in items:
        if not isinstance(it, dict):
            continue
        t = it.get("type")
        if t == "Sequence":
            fns.extend(_compile_normalizer(it.get("normalizers")
                                          or it.get("normalizer")) or [])
        elif t == "Replace":
            content = it.get("content", "")
            pat = it.get("pattern")
            if isinstance(pat, dict):
                if "String" in pat:
                    p = pat["String"]
                    fns.append(lambda s, p=p, c=content: s.replace(p, c))
                elif "Regex" in pat:
                    try:
                        rx = re.compile(pat["Regex"])
                    except re.error:
                        continue
                    repl = content.replace("\\", "\\\\")
                    fns.append(lambda s, rx=rx, repl=repl: rx.sub(repl, s))
            elif isinstance(pat, str):
                fns.append(lambda s, p=pat, c=content: s.replace(p, c))
        elif t in ("NFC", "NFKC", "NFD", "NFKD"):
            form = t
            fns.append(lambda s, f=form: unicodedata.normalize(f, s))
        elif t == "Lowercase":
            fns.append(lambda s: s.lower())
        elif t == "Uppercase":
            fns.append(lambda s: s.upper())
        elif t == "Strip":
            fns.append(lambda s: s.strip())
        elif t == "Prepend":
            c = it.get("content", "")
            fns.append(lambda s, c=c: c + s)
        elif t == "Append":
            c = it.get("content", "")
            fns.append(lambda s, c=c: s + c)
    if not fns:
        return None

    def apply(s):
        for f in fns:
            s = f(s)
        return s

    return apply


def _split_pieces(s, rx, behavior):
    """按正则切分并按 behavior 组合片段。"""
    matches = list(rx.finditer(s))
    if not matches:
        return [s] if s else []
    segs = []          # (文本, 是否命中)
    pos = 0
    for m in matches:
        if m.start() > pos:
            segs.append((s[pos:m.start()], False))
        segs.append((m.group(0), True))
        pos = m.end()
    if pos < len(s):
        segs.append((s[pos:], False))

    if behavior == "Removed":
        out = [t for t, hit in segs if not hit]
    elif behavior == "Isolated":
        out = [t for t, _ in segs]
    elif behavior == "MergedWithPrevious":
        out = []
        for t, hit in segs:
            if hit and out:
                out[-1] += t
            else:
                out.append(t)
    elif behavior == "MergedWithNext":
        out = []
        for t, hit in segs:
            if hit and len(out) < len(segs) - 1:
                # 合并到下一个片段：先占位，等下一段来时并入
                out.append(t)
                out.append(None)       # None = 待合并
            else:
                if out and out[-1] is None:
                    out[-2] += t
                    out.pop()
                else:
                    out.append(t)
        out = [x for x in out if x is not None]
    elif behavior == "Contiguous":
        out = []
        buf = ""
        for t, hit in segs:
            if hit:
                buf += t
            else:
                if buf:
                    out.append(buf)
                    buf = ""
                out.append(t)
        if buf:
            out.append(buf)
    else:
        out = [t for t, _ in segs]
    return [p for p in out if p]


def _compile_pretokenizer(spec):
    """把 HF pre_tokenizer 配置编译成 str -> list[str]（切成"词"）。"""
    if not spec:
        return None
    items = spec if isinstance(spec, list) else [spec]
    steps = []
    for it in items:
        if not isinstance(it, dict):
            continue
        t = it.get("type")
        if t == "Sequence":
            sub = _compile_pretokenizer(it.get("pretokenizers"))
            if sub:
                steps.append(sub)
        elif t == "Split":
            pat = it.get("pattern")
            behavior = it.get("behavior", "Isolated")
            rx = None
            if isinstance(pat, dict):
                if "String" in pat:
                    rx = re.compile(re.escape(pat["String"]))
                elif "Regex" in pat:
                    try:
                        rx = re.compile(pat["Regex"])
                    except re.error:
                        rx = None
            elif isinstance(pat, str):
                rx = re.compile(re.escape(pat))
            if rx is not None:
                steps.append(lambda s, rx=rx, b=behavior: _split_pieces(s, rx, b))
        elif t == "Metaspace":
            repl = it.get("replacement", SP_SPACE)
            prepend = it.get("prepend_scheme", "always")
            split = it.get("split", True)
            if split:
                steps.append(lambda s, r=repl: s.replace(" ", r))
            if prepend == "always":
                steps.append(lambda s, r=repl: r + s)
            elif prepend == "first":
                steps.append(lambda s, r=repl: (r + s) if s else s)
    if not steps:
        return None

    def apply(s):
        for st in steps:
            s = st(s)
        return s

    return apply


class SentencePieceTokenizer:
    """SentencePiece 风格分词器（Gemma / T5 / 原生 SP 系）。

    与 GPT-2 字节级 BPE 的三处根本差异：
      1. 空格 -> "▁"(U+2581)，不是 GPT-2 的 "Ġ"
      2. 未登录字符走 byte fallback（`<0xXX>`），不是 GPT-2 的 256 字节映射
      3. 解码要反解 byte fallback 并把 "▁" 还原成空格
    """

    def __init__(self, vocab, merges, normalizer=None, pretokenizer=None,
                 special_tokens=None, byte_fallback=True, unk_token="<unk>",
                 hidden_tokens=None):
        self.vocab = vocab                     # token(str) -> id
        self.special = special_tokens or {}    # token(str) -> id
        # 只隐藏 special=true 的 token（<bos>/<eos>/<start_of_turn>…）。
        # 注意: Gemma 的 added_tokens 里 249 条里只有 6 条是 special,
        # 其余（如 '\n'、'▁▁'、'<unused0>'）是普通文本 token, 必须渲染。
        hidden = set(hidden_tokens) if hidden_tokens is not None else set(self.special)
        self.decoder = {v: k for k, v in vocab.items() if k not in hidden}
        self.byte_fallback = bool(byte_fallback)
        self._normalizer = normalizer
        self._pretokenizer = pretokenizer
        self.unk_id = vocab.get(unk_token)
        # byte fallback 表: 字节值 -> token id
        self._byte_ids = {}
        if self.byte_fallback:
            for b in range(256):
                tid = vocab.get("<0x%02X>" % b)
                if tid is not None:
                    self._byte_ids[b] = tid
        # merges -> rank。key 用 "左\0右" 单字符串, 省一半对象数
        # (Gemma 有 58 万条 merge, 用 tuple 会多占 ~70MB)
        self.ranks = {}
        for i, m in enumerate(merges):
            if isinstance(m, str):
                # rsplit: 合并项本身可能含空格（如 "\n"*16 + " " + "\n"）
                parts = m.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                left, right = parts
            else:
                left, right = m[0], m[1]
            self.ranks[left + "\0" + right] = i

    # ------------------------------------------------------------------

    def _rank(self, left, right):
        return self.ranks.get(left + "\0" + right)

    def _bpe(self, symbols):
        """符号序列 -> 合并后的符号序列（按 rank 贪心，堆加速）。

        用最小堆 + 双向链表: O(n log n)，能吃下 Gemma 的 58 万条 merge
        和整段文本（SentencePiece 的 pre-tokenizer 常退化成"整段一个词"）。
        """
        n = len(symbols)
        if n < 2:
            return symbols
        import heapq
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        alive = [True] * n
        heap = []
        for i in range(n - 1):
            r = self._rank(symbols[i], symbols[i + 1])
            if r is not None:
                heap.append((r, i))
        heapq.heapify(heap)
        while heap:
            r, i = heapq.heappop(heap)
            if not alive[i]:
                continue
            j = nxt[i]
            if j >= n or not alive[j]:
                continue
            # 合并后左符号已变 -> 旧的 rank 失效，重新查
            if self._rank(symbols[i], symbols[j]) != r:
                continue
            symbols[i] = symbols[i] + symbols[j]
            alive[j] = False
            q = nxt[j]
            nxt[i] = q
            if q < n:
                prev[q] = i
            p = prev[i]
            if p >= 0:
                r2 = self._rank(symbols[p], symbols[i])
                if r2 is not None:
                    heapq.heappush(heap, (r2, p))
            if q < n:
                r3 = self._rank(symbols[i], symbols[q])
                if r3 is not None:
                    heapq.heappush(heap, (r3, i))
        out = []
        i = 0
        while i < n:
            out.append(symbols[i])
            i = nxt[i]
        return out

    def _symbols(self, word):
        """一个"词" -> 初始符号列表（含 byte fallback 展开）。"""
        syms = []
        for ch in word:
            tid = self.vocab.get(ch)
            if tid is not None:
                syms.append(ch)
            elif self.byte_fallback:
                for b in ch.encode("utf-8"):
                    if b in self._byte_ids:
                        syms.append("<0x%02X>" % b)
                    elif self.unk_id is not None:
                        syms.append("<unk>")
            elif self.unk_id is not None:
                syms.append("<unk>")
        return syms

    # ------------------------------------------------------------------

    def encode(self, text: str, allow_special: bool = False):
        """文本 -> token id 列表。"""
        if allow_special and self.special:
            pattern = "(" + "|".join(re.escape(t) for t in
                                     sorted(self.special, key=len, reverse=True)) + ")"
            ids = []
            for piece in re.split(pattern, text):
                if not piece:
                    continue
                if piece in self.special:
                    ids.append(self.special[piece])
                    continue
                ids.extend(self._encode_plain(piece))
            return ids
        return self._encode_plain(text)

    def _encode_plain(self, text: str):
        if self._normalizer is not None:
            text = self._normalizer(text)
        words = self._pretokenizer(text) if self._pretokenizer else ([text] if text else [])
        ids = []
        for w in words:
            syms = self._bpe(self._symbols(w))
            for s in syms:
                tid = self.vocab.get(s)
                if tid is None:
                    tid = self.unk_id
                if tid is not None:
                    ids.append(tid)
        return ids

    def piece_bytes(self, piece: str) -> bytes:
        """token 文本 -> 原始字节（供流式增量解码用）。"""
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            try:
                return bytes([int(piece[3:5], 16)])
            except ValueError:
                pass
        return piece.replace(SP_SPACE, " ").encode("utf-8")

    def decode(self, ids):
        """token id -> 文本。"""
        out = []
        buf = bytearray()

        def flush():
            if buf:
                out.append(bytes(buf).decode("utf-8", errors="replace"))
                del buf[:]

        for i in ids:
            piece = self.decoder.get(int(i))
            if piece is None:
                continue
            if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                try:
                    buf.append(int(piece[3:5], 16))
                    continue
                except ValueError:
                    pass
            flush()
            out.append(piece.replace(SP_SPACE, " "))
        flush()
        return "".join(out)

    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict):
        model = data.get("model", {})
        vocab = model.get("vocab", {})
        merges = model.get("merges", [])
        normalizer = _compile_normalizer(data.get("normalizer"))
        pretokenizer = _compile_pretokenizer(data.get("pre_tokenizer"))
        special = {}
        hidden = set()
        for t in data.get("added_tokens", []) or []:
            if isinstance(t, dict) and t.get("content") is not None:
                special[t["content"]] = t.get("id")
                if t.get("special"):
                    hidden.add(t["content"])
        unk = model.get("unk_token") or "<unk>"
        return cls(vocab, merges, normalizer, pretokenizer, special,
                   byte_fallback=bool(model.get("byte_fallback", False)),
                   unk_token=unk, hidden_tokens=hidden)

    @classmethod
    def from_file(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


# ==========================================================================
# 风格自动识别
# ==========================================================================

def detect_style(data: dict) -> str:
    """判断 tokenizer.json 属于哪种风格: "sp" / "bpe"。

    判据（任一命中即 SP 风格）：
      - model.byte_fallback == True（SP 的兜底机制）
      - decoder 里出现 "▁"（SP 的空格标记）
      - normalizer 里出现 "▁"
    GPT-2 字节级 BPE（Llama-3 / Qwen）三条都不满足。
    """
    model = data.get("model", {}) or {}
    if model.get("byte_fallback"):
        return "sp"
    blob = json.dumps(data.get("decoder"), ensure_ascii=False) + \
        json.dumps(data.get("normalizer"), ensure_ascii=False) + \
        json.dumps(data.get("pre_tokenizer"), ensure_ascii=False)
    if SP_SPACE in blob:
        return "sp"
    return "bpe"


def tokenizer_from_dict(data: dict):
    """按风格自动构造分词器。"""
    if detect_style(data) == "sp":
        return SentencePieceTokenizer.from_dict(data)
    return BPETokenizer.from_dict(data)



def _extract_pattern(pre):
    """从 pre_tokenizer 配置里找 Split 的 Regex 模式。"""
    if not pre:
        return None
    items = pre if isinstance(pre, list) else [pre]
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "Split":
            p = item.get("pattern")
            if isinstance(p, dict):
                pat = p.get("Regex") or p.get("String")
                if pat:
                    return _translate_pattern(pat)
            elif isinstance(p, str):
                return _translate_pattern(p)
    return None


def _read_model_config(model_dir):
    """读 tokenizer_config.json -> {chat_template, bos_token, eos_token}。

    官方模型的对话模板在 chat_template(jinja2) 里; 不读它就得为每个家族
    手写模板, 必然对不上(Qwen 缺 im_start 标签, Llama-3 格式不对…)。
    """
    import os
    out = {"chat_template": None, "bos_token": "", "eos_token": ""}
    p = os.path.join(model_dir, "tokenizer_config.json")
    if not os.path.exists(p):
        return out
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return out
    ct = d.get("chat_template")
    if isinstance(ct, dict):
        # 多个变体(tools / tool_use / default) -> 取 default
        ct = ct.get("default") or (list(ct.values())[0] if ct else None)
    out["chat_template"] = ct if isinstance(ct, str) else None
    for k in ("bos_token", "eos_token"):
        v = d.get(k)
        if isinstance(v, dict):
            # 可能是 {"content": "<|begin_of_text|>", "lstrip": ..., ...}
            v = v.get("content")
        if isinstance(v, str) and v:
            out[k] = v
    return out


def load_tokenizer(path: str):
    """加载 tokenizer.json（自动识别 GPT-2 / SentencePiece 风格）。

    顺带读同目录的 tokenizer_config.json: 对话模板(jinja) + bos/eos。
    """
    import os
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tok = tokenizer_from_dict(data)
    cfg = _read_model_config(os.path.dirname(os.path.abspath(path)))
    tok.chat_template = cfg["chat_template"]
    tok.bos_token = cfg["bos_token"]
    tok.eos_token = cfg["eos_token"]
    # bos/eos 兜底: 从词表的 special token 里找(Llama-3 的 bos 只在
    # added_tokens 里, tokenizer_config 有时写成空)
    if not tok.bos_token:
        for name in ("<|begin_of_text|>", "<bos>"):
            if name in getattr(tok, "special", {}):
                tok.bos_token = name
                break
    if not tok.eos_token:
        for name in ("<|eot_id|>", "<|end_of_text|>", "<eos>"):
            if name in getattr(tok, "special", {}):
                tok.eos_token = name
                break
    return tok


def load_tokenizer_bytes(data: bytes):
    """从字节加载 tokenizer(.acorn v2 内嵌 token 时用)。"""
    import json as _json
    return tokenizer_from_dict(_json.loads(bytes(data).decode("utf-8")))
