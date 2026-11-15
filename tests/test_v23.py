"""
test_v23.py — .acorn v2: 一个文件 = 一个完整大模型
====================================================
v2 新增(全部可选, v1 读取器忽略):
  - 内嵌 tokenizer.json  => acorn.load(path) 不再需要外部 tokenizer 文件
  - 内嵌多模态旁挂(.mm) => 视觉塔随模型走
  - 训练状态段         => 训练产物与推理产物同格式
  - 每张量 crc32       => 损坏检测
CLI: acorn pack / acorn inspect
"""
import io
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
import importlib  # noqa: E402
# 注意: acorn.pack 这个名字在包命名空间里被同名函数遮蔽, 必须用 importlib 取模块
PK = importlib.import_module("acorn.pack")  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def _tiny_model_bytes():
    """造一个最小 .acorn(2 个张量) + 一个假 tokenizer.json。"""
    import numpy as np
    from acorn.pack import quantize_int4_blocks
    tmp = tempfile.mkdtemp(prefix="acorn_v23_")
    tok = {"model": {"vocab": {"a": 0, "b": 1, "c": 2}, "merges": []},
           "added_tokens": [{"content": "<image>", "id": 3}]}
    tok_path = os.path.join(tmp, "tokenizer.json")
    with open(tok_path, "w", encoding="utf-8") as f:
        json.dump(tok, f)
    w = np.arange(8, dtype=np.float32).reshape(4, 2)
    pk, sc = quantize_int4_blocks(w.T)     # 块布局 (in,out)
    specs = [{"name": "w", "dtype": "int4", "shape": [2, 4], "data": pk,
              "scales": sc, "layout": "blocks"},
             {"name": "b", "dtype": "fp32", "shape": [2],
              "data": np.zeros(2, dtype=np.float32).tobytes(), "scales": None}]
    path = os.path.join(tmp, "m.acorn")
    PK.save_acorn(path, {"arch": "llama", "vocab_size": 4, "d_model": 2,
                         "n_layers": 1, "n_heads": 1, "n_kv_heads": 1,
                         "ffn_dim": 4, "ctx": 16},
                  specs, vocab=[0, 1, 2])
    return tmp, path, tok_path


def test_embedded_tokenizer():
    tmp, path, tok_path = _tiny_model_bytes()
    try:
        with open(tok_path, "rb") as f:
            tok_bytes = f.read()
        # 重新写一次(带内嵌段)
        out = os.path.join(tmp, "m2.acorn")
        _rewrite_with_sections(path, out, tokenizer_bytes=tok_bytes)
        d = PK.load_acorn_full(out)
        assert d["tokenizer_bytes"] == tok_bytes, "内嵌 tokenizer 字节不一致"
        assert d["version"] == 2
        # 用内嵌 tokenizer 直接构造
        from acorn.tokenizer import load_tokenizer_bytes
        tok = load_tokenizer_bytes(d["tokenizer_bytes"])
        assert tok.special.get("<image>") == 3, tok.special
        assert tok.encode("abc") == [0, 1, 2]
        ok("内嵌 tokenizer(字节往返 + 可用)", True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _rewrite_with_sections(src, out, tokenizer_bytes=None, multimodal_bytes=None,
                           crc=False):
    import struct
    import zlib
    with open(src, "rb") as f:
        raw = f.read()
    hlen = struct.unpack(">I", raw[10:14])[0]
    header = json.loads(raw[14:14 + hlen].decode("utf-8"))
    blob = bytearray(raw[14 + hlen:])
    if tokenizer_bytes:
        header["tokenizer"] = {"offset": len(blob), "nbytes": len(tokenizer_bytes)}
        blob.extend(tokenizer_bytes)
    if multimodal_bytes:
        header["multimodal"] = {"offset": len(blob), "nbytes": len(multimodal_bytes)}
        blob.extend(multimodal_bytes)
    if crc:
        for e in header["tensors"]:
            off, nb = e["offset"], e["data_nbytes"]
            e["crc32"] = zlib.crc32(bytes(blob[off:off + nb])) & 0xFFFFFFFF
    hj = json.dumps(header, ensure_ascii=True).encode("utf-8")
    with open(out, "wb") as f:
        f.write(PK.MAGIC)
        f.write(struct.pack(">H", 2))
        f.write(struct.pack(">I", len(hj)))
        f.write(hj)
        f.write(bytes(blob))
    return out


def test_crc_detect_corruption():
    tmp, path, tok_path = _tiny_model_bytes()
    try:
        out = os.path.join(tmp, "c.acorn")
        _rewrite_with_sections(path, out, crc=True)
        d = PK.load_acorn_full(out, verify=True)      # 正常应通过
        assert d["tensors"], "张量缺失"
        # 破坏一个字节 -> 校验必须失败
        with open(out, "r+b") as f:
            f.seek(-3, os.SEEK_END)
            b = f.read(1)
            f.seek(-3, os.SEEK_END)
            f.write(bytes([b[0] ^ 0xFF]))
        try:
            PK.load_acorn_full(out, verify=True)
            raise AssertionError("crc 未发现损坏")
        except ValueError as e:
            assert "校验失败" in str(e), e
        ok("crc32 损坏检测", True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_v1_still_readable():
    """v1 文件(无内嵌段)必须照常读。"""
    tmp, path, tok_path = _tiny_model_bytes()
    try:
        cfg, tensors, vocab = PK.load_acorn(path)
        assert "w" in tensors and vocab == [0, 1, 2]
        d = PK.load_acorn_full(path)
        assert d["tokenizer_bytes"] is None
        assert d["multimodal_bytes"] is None
        ok("v1 向后兼容(无内嵌段)", True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_cli_pack_inspect():
    """CLI: pack 合并 + inspect 展示。"""
    tmp, path, tok_path = _tiny_model_bytes()
    try:
        from acorn.__main__ import main
        out = os.path.join(tmp, "cli.acorn")
        rc = main(["pack", "--src", path, "--out", out, "--tokenizer", tok_path])
        assert rc in (0, None), rc
        d = PK.load_acorn_full(out)
        assert d["tokenizer_bytes"], "CLI pack 未内嵌 tokenizer"
        # inspect 不应崩
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            main(["inspect", out])
        finally:
            sys.stdout = old
        text = buf.getvalue()
        assert "内嵌段" in text and "tokenizer" in text, text[:200]
        ok("CLI pack / inspect", True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.23 .acorn v2 单文件模型自测")
    test_embedded_tokenizer()
    test_crc_detect_corruption()
    test_v1_still_readable()
    test_cli_pack_inspect()
    print(f"\n全部通过 ({PASS} 项)")
