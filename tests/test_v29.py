"""
test_v29.py — 授权系统回归(RSA-1024 非对称签名)
================================================
安全模型: 开发者持私钥签名(tools/keygen.py, 不进包), 用户代码只有公钥验证。
测试里的"签名"直接用已知私钥(仅测试环境, 不随 pip 分发)。
"""
import base64
import datetime
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import acorn  # noqa: E402
from acorn import license as LIC  # noqa: E402

PASS = 0
SKIP = 0

# 测试用公钥来自运行时(公开); 私钥从本地读取, 绝不进 git。
_N = LIC._RSA_N


def _load_test_key():
    """签名私钥只从本地取(环境变量或 tools/release_key.txt), 不进仓库。

    公开仓库 clone 下来没有私钥 -> 签名类测试自动跳过 —— 任何人
    拿到源码都无法伪造授权 key(这正是授权体系的安全保证)。
    """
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


def skip(name, why):
    global SKIP
    SKIP += 1
    print(f"  [skip] {name} ({why})")


def _sign(fingerprint, days=0):
    """用私钥生成测试 key(模拟 tools/keygen.py)。"""
    expiry = "permanent" if days == 0 else (
        datetime.date.today() + datetime.timedelta(days=days)).isoformat()
    payload = f"{LIC._PRODUCT}:{fingerprint}:{expiry}"
    h = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:16], "big")
    sig = pow(h, _D, _N)
    raw = sig.to_bytes(128, "big") + payload.encode()
    b32 = base64.b32encode(raw).decode().rstrip("=").lower()
    return "-".join(b32[i:i+5] for i in range(0, len(b32), 5))


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_fingerprint_stable():
    ok("指纹稳定", LIC.fingerprint() == LIC.fingerprint(),
       f"({LIC.fingerprint()[:16]}…)")


def test_permanent_key():
    if not _HAS_KEY:
        skip("永久 key 签名+验证", "无私钥(公开仓库模式)")
        return
    key = _sign(LIC.fingerprint(), days=0)
    r = LIC.verify_key(key)
    assert r["valid"] and r["permanent"], r
    ok("永久 key 签名+验证", True, f"({len(key)} 字符)")


def test_trial_key():
    if not _HAS_KEY:
        skip("试用 key(7 天)", "无私钥(公开仓库模式)")
        return
    key = _sign(LIC.fingerprint(), days=7)
    r = LIC.verify_key(key)
    assert r["valid"] and r["days_left"] == 7, r
    ok("试用 key(7 天)", True, f"(剩 {r['days_left']} 天)")


def test_invalid_key():
    r = LIC.verify_key("garbage")
    assert not r["valid"]
    ok("垃圾 key 被拒", True)


def test_wrong_machine():
    if not _HAS_KEY:
        skip("他人机器 key 被拒", "无私钥(公开仓库模式)")
        return
    key = _sign("deadbeef" * 4, days=0)     # 给别人的机器签的
    r = LIC.verify_key(key)                  # 在我的机器上验证
    assert not r["valid"], r
    ok("他人机器 key 被拒", True, f"({r.get('error', '')})")


def test_forged_signature():
    """用错误私钥签名 -> 验证失败(RSA 的核心安全保证)。"""
    fake_payload = f"{LIC._PRODUCT}:{LIC.fingerprint()}:permanent"
    fake_h = int.from_bytes(
        hashlib.sha256(fake_payload.encode()).digest()[:16], "big")
    fake_sig = pow(fake_h, 12345, _N)     # 错误的"私钥"(公钥运算即可, 无需真私钥)
    raw = fake_sig.to_bytes(128, "big") + fake_payload.encode()
    b32 = base64.b32encode(raw).decode().rstrip("=").lower()
    key = "-".join(b32[i:i+5] for i in range(0, len(b32), 5))
    r = LIC.verify_key(key)
    assert not r["valid"], r
    ok("伪造签名被拒", True, f"({r.get('error', '')})")


def test_activate_and_check():
    if not _HAS_KEY:
        skip("激活 + 状态", "无私钥(公开仓库模式)")
        return
    path = LIC._license_path()
    backup = open(path).read() if os.path.exists(path) else None
    try:
        key = _sign(LIC.fingerprint(), days=0)
        LIC.activate(key)
        s = LIC.check_license()
        assert s["status"] == "licensed" and s["permanent"], s
        ok("激活 + 状态", True, f"({s['message']})")
        os.remove(path)
        s2 = LIC.check_license()
        assert s2["status"] == "trial", s2
        ok("清除后回到试用", True)
    finally:
        if backup:
            open(path, "w").write(backup)
        elif os.path.exists(path):
            os.remove(path)


def test_tamper():
    if not _HAS_KEY:
        skip("篡改 key 被拒", "无私钥(公开仓库模式)")
        return
    key = _sign(LIC.fingerprint(), days=0)
    # 改中间一个字符(改末尾可能不影响签名字节, 因为 padding)
    mid = len(key) // 2
    ch = key[mid]
    tampered = key[:mid] + ("a" if ch != "a" else "b") + key[mid+1:]
    r = LIC.verify_key(tampered)
    assert not r["valid"], f"篡改后仍有效! {r}"
    ok("篡改 key 被拒", True)


def test_no_generate_in_public():
    """确认公开模块没有 generate_key(只有验证, 没有签名)。"""
    assert not hasattr(LIC, "generate_key"), "公开模块不应有 generate_key!"
    assert not hasattr(LIC, "sign_key"), "公开模块不应有 sign_key!"
    assert not hasattr(LIC, "_SECRET"), "公开模块不应有 _SECRET!"
    ok("公开模块无签名能力", True, "(只有公钥验证)")


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.29 授权系统回归(RSA)")
    test_fingerprint_stable()
    test_permanent_key()
    test_trial_key()
    test_invalid_key()
    test_wrong_machine()
    test_forged_signature()
    test_activate_and_check()
    test_tamper()
    test_no_generate_in_public()
    extra = f", 跳过 {SKIP} 项" if SKIP else ""
    print(f"\n全部通过 ({PASS} 项{extra})")
