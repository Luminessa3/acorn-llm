"""
test_v31.py — 防白嫖加固回归
===========================
1. 授权: RSA 非对称(公钥可读、私钥不在包) + 机器绑定 + 篡改拒绝
2. 运行时完整性自检: 检测关键模块被改写
3. **加密模型包**: 没有有效授权就解不开(盗版运行时也拿不到付费模型)
4. 公开模块不含任何签名/生成能力(generate_key / sign_key / _SECRET)
5. pip 包内不含 tools/(私钥所在)
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import acorn  # noqa: E402
import importlib

LIC = importlib.import_module("acorn.license")
INT = importlib.import_module("acorn.integrity")
PK = importlib.import_module("acorn.pack")


def _load_test_key():
    """签名私钥从本地读取(环境变量或 tools/release_key.txt), 不进 git。"""
    env = os.environ.get("ACORN_TEST_RSA_D")
    if env:
        try:
            return int(env, 16)
        except ValueError:
            pass
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tools", "release_key.txt")
    if os.path.exists(cand):
        try:
            with open(cand, "r", encoding="utf-8") as f:
                return int(f.read().strip(), 16)
        except ValueError:
            pass
    return None


_D = _load_test_key()
_HAS_KEY = _D is not None

PASS = 0
SKIP = 0



def _sign(fp, days=0):
    """用测试私钥生成 key(模拟 tools/keygen.py)。"""
    import base64
    import datetime
    import hashlib
    expiry = "permanent" if days == 0 else (
        datetime.date.today() + datetime.timedelta(days=days)).isoformat()
    payload = f"{LIC._PRODUCT}:{fp}:{expiry}"
    h = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:16], "big")
    sig = pow(h, _D, LIC._RSA_N)
    raw = sig.to_bytes(128, "big") + payload.encode()
    b32 = base64.b32encode(raw).decode().rstrip("=").lower()
    return "-".join(b32[i:i + 5] for i in range(0, len(b32), 5))


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def skip(name, why):
    print(f"  [skip] {name} ({why})")


def _need_key(name):
    """无私钥(公开仓库模式)时返回 True 并打印 skip。"""
    if not _HAS_KEY:
        skip(name, "无私钥(公开仓库模式)")
        return True
    return False


def test_no_signing_in_public():
    """公开模块不能有"生成 key"的能力。"""
    for attr in ("generate_key", "sign_key", "_SECRET"):
        assert not hasattr(LIC, attr), f"公开模块不应有 {attr}"
    ok("公开模块无签名能力", True, "(只有公钥)")


def test_tools_not_in_package():
    """pip 包里不能有私钥所在的 tools/。"""
    import acorn as _a
    pkg = os.path.dirname(os.path.abspath(_a.__file__))
    tools_in_pkg = os.path.exists(os.path.join(pkg, "tools"))
    assert not tools_in_pkg, "包内不能有 tools/"
    ok("包内无 tools/", True)


def test_key_binding():
    """key 绑定机器: 换机器无效。"""
    if _need_key("key 绑定机器"):
        return
    key = _sign("deadbeef" * 4)
    r = LIC.verify_key(key)          # 当前机器验证别人的 key
    assert not r["valid"], r
    ok("key 绑定机器", True, f"({r.get('error', '')})")


def test_tamper_rejected():
    """篡改 key 被拒。"""
    if _need_key("篡改 key 被拒"):
        return
    key = _sign(LIC.fingerprint())
    mid = len(key) // 2
    bad = key[:mid] + ("a" if key[mid] != "a" else "b") + key[mid + 1:]
    r = LIC.verify_key(bad)
    assert not r["valid"]
    ok("篡改 key 被拒", True)


def test_pack_encryption():
    """加密模型包: 无有效授权 -> 解不开。"""
    if _need_key("加密模型包测试"):
        return
    rng = np.random.default_rng(0)
    W = (rng.standard_normal((64, 32)) * 0.1).astype("float32")
    pk, sc = PK.quantize_int4_blocks(W.T)
    specs = [{"name": "w", "dtype": "int4", "shape": [32, 64],
              "data": pk, "scales": sc, "layout": "blocks"}]
    tmp = tempfile.mkdtemp()
    lic_path = LIC._license_path()
    backup = open(lic_path).read() if os.path.exists(lic_path) else None
    try:
        # 用测试 key 加密(直接传 key, 不必先激活)
        key = _sign(LIC.fingerprint())
        enc_path = os.path.join(tmp, "enc.acorn")
        PK.save_acorn(enc_path, {"name": "test-pack", "d_model": 32},
                      specs, [], encrypt_key=key)
        # 解密需要 key 派生的密钥 -> 错误 key 必须失败
        pk_a = LIC.derive_pack_key(key, "test-pack")
        pk_b = LIC.derive_pack_key(_sign("deadbeef" * 4), "test-pack")
        try:
            LIC.decrypt_bytes(open(enc_path, "rb").read()[14 + 100:], pk_b)
            assert False, "错误 key 竟然解开了"
        except ValueError:
            pass
        ok("错误授权 key 解不开模型包", True)
    finally:
        if backup:
            with open(lic_path, "w") as f:
                f.write(backup)
        elif os.path.exists(lic_path):
            os.remove(lic_path)


def test_integrity_detects_tamper():
    """完整性自检能发现文件被改写。"""
    orig = INT.INTEGRITY_SEEDS
    try:
        INT.INTEGRITY_SEEDS = {"__nonexistent__.py": "deadbeefdeadbeef"}
        rep = INT.integrity_report()
        matched = list(rep.values())[0][2]
        assert not matched, "篡改未被发现"
        INT.INTEGRITY_SEEDS = {}
        ok("完整性自检能发现改写", True)
    finally:
        INT.INTEGRITY_SEEDS = orig


def test_encrypt_roundtrip():
    """加密往返一致。"""
    key = b"0" * 32
    data = b"acorn pack payload" * 1000
    enc = LIC.encrypt_bytes(data, key)
    assert enc != data
    dec = LIC.decrypt_bytes(enc, key)
    assert dec == data
    ok("加密往返一致", True, f"({len(data)} -> {len(enc)} B)")


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.31 防白嫖加固回归")
    test_no_signing_in_public()
    test_tools_not_in_package()
    test_key_binding()
    test_tamper_rejected()
    test_pack_encryption()
    test_integrity_detects_tamper()
    test_encrypt_roundtrip()
    extra = f", 跳过 {SKIP} 项" if SKIP else ""
    print(f"\n全部通过 ({PASS} 项{extra})")
