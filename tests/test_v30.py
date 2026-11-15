"""
test_v30.py — 崩溃容错 + 模型签名回归
======================================
P0-5: .acorn 张量损坏 -> 不崩溃, 填零 + 告警
P0-6: 模型签名 -> 篡改一个字节即拒绝加载
"""
import base64
import hashlib
import os
import struct
import sys
import tempfile
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import acorn  # noqa: E402
import importlib
PK = importlib.import_module("acorn.pack")

PASS = 0



def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def _make_model(path, sign=False, crc=True):
    """创建一个小 .acorn 测试模型。"""
    rng = np.random.default_rng(0)
    W = rng.standard_normal((64, 32)).astype("float32") * 0.1
    packed, scales = PK.quantize_int4_blocks(W.T)
    specs = [{"name": "model.layers.0.mlp.down_proj.weight",
              "dtype": "int4", "shape": [32, 64],
              "data": packed, "scales": scales, "layout": "blocks"}]
    PK.save_acorn(path, {"d_model": 32, "n_layers": 1}, specs, [],
                  crc=crc, sign=sign)
    return path


def test_crash_resilience():
    """P0-5: 损坏一个张量的数据 -> 不崩溃, 填零 + 告警。"""
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "corrupt.acorn")
    _make_model(path, crc=True)

    # 读原文件
    with open(path, "rb") as f:
        data = bytearray(f.read())

    # 找到数据区(跳过 magic+version+hlen+header)
    hlen = struct.unpack(">I", data[10:14])[0]
    data_start = 14 + hlen

    # 破坏数据区的一个字节
    data[data_start + 10] ^= 0xFF
    with open(path, "wb") as f:
        f.write(data)

    # 加载(repair 模式): 不应该崩溃
    import importlib
    PK2 = importlib.import_module("acorn.pack")
    result = PK2.load_acorn_full(path)
    assert "model.layers.0.mlp.down_proj.weight" in result["tensors"], \
        "张量丢失"
    ok("损坏张量不崩溃", True,
       f"(warnings: {len(result.get('warnings', []))})")
    assert result.get("warnings"), "应有告警"

    # 严格模式应该报错
    try:
        PK2.load_acorn_full(path, verify=True)
        assert False, "verify 模式应该报错"
    except ValueError as e:
        ok("严格模式报错", True, f"({str(e)[:40]}…)")
    os.remove(path)


def test_model_signing():
    """P0-6: 签名后的模型被篡改 -> 拒绝加载。"""
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "signed.acorn")
    _make_model(path, sign=True)

    # 正常加载: 应该通过
    cfg, tensors, _ = PK.load_acorn(path)
    assert "model.layers.0.mlp.down_proj.weight" in tensors
    ok("签名模型正常加载", True)

    # 篡改一个字节 -> 拒绝
    with open(path, "rb") as f:
        data = bytearray(f.read())
    hlen = struct.unpack(">I", data[10:14])[0]
    data[14 + hlen + 5] ^= 0xFF      # 篡改数据区
    tampered = os.path.join(tmp, "tampered.acorn")
    with open(tampered, "wb") as f:
        f.write(data)
    try:
        PK.load_acorn(tampered)
        assert False, "篡改后应该拒绝加载"
    except ValueError as e:
        assert "签名" in str(e) or "篡改" in str(e), str(e)
        ok("篡改后拒绝加载", True, f"({str(e)[:50]}…)")

    os.remove(path)
    os.remove(tampered)


def test_unsigned_ok():
    """未签名的模型照常加载(签名是可选的)。"""
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "unsigned.acorn")
    _make_model(path, sign=False)
    cfg, tensors, _ = PK.load_acorn(path)
    ok("未签名模型照常加载", True)
    os.remove(path)


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.30 崩溃容错 + 模型签名回归")
    test_crash_resilience()
    test_model_signing()
    test_unsigned_ok()
    print(f"\n全部通过 ({PASS} 项)")
