"""
test_v36.py — 授权体系安全回归 v2(跨机加密 / 完整性种子 / 防篡改耦合)
==================================================================
修复回归(每个都对应一个真实发现的问题):

  A. **跨机器加密包**(商业级 bug): derive_pack_key 曾混入"加密方"指纹,
     卖家加密的包买家永远解不开 —— 测试只测了同机 happy path 没发现。
     现在: 加密方显式传买家指纹 `derive_pack_key(key, model_id, fp=买家)`,
     save_acorn 支持 `"<key>@<买家指纹>"` 语法。
  B. **完整性自检真启用**: 种子文件随 wheel 分发并带 RSA 签名;
     改受保护文件 / 改种子 / 删种子 三条路都被堵。
  C. 加密模型包加载强制自检(require_integrity)。
  D. license.py 自身的授权校验被改 → 模型包解不开(种子哈希不匹配)。
  E. 指纹不再含主机名(改计算机名不该把买断 key 变废纸)。
"""
import base64
import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

import acorn  # noqa: E402
import importlib
from acorn import license as LIC  # noqa: E402
from acorn import integrity as INT  # noqa: E402

PK = importlib.import_module("acorn.pack")

PASS = 0


# 测试私钥从本地读取(环境变量 ACORN_TEST_RSA_D 或 tools/release_key.txt),
# 绝不进 git —— 公开仓库 clone 后签名类测试自动跳过(拿不到伪造 key 的能力)。
def _load_test_key():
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
    global PASS
    print(f"  [skip] {name} ({why})")


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def _sign_seeds(files: dict) -> dict:
    data = {"version": 1, "files": files}
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=True).encode()
    h = int.from_bytes(hashlib.sha256(canonical).digest()[:16], "big")
    sig = pow(h, _D, LIC._RSA_N)
    data["sig"] = base64.b64encode(sig.to_bytes(128, "big")).decode()
    return data


def _write_test_seeds(tmp):
    """对当前源码生成(测试私钥签名的)种子文件, 让 integrity 启用。"""
    files = {}
    for rel in INT.PROTECTED_FILES:
        sha = INT._file_sha(os.path.join(INT._pkg_dir(), rel))
        assert sha, f"受保护文件缺失: {rel}"
        files[rel.replace("\\", "/")] = sha
    path = os.path.join(tmp, "_integrity_seeds.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_sign_seeds(files), f, indent=1)
    return path


def _sign(fingerprint, days=0):
    import datetime
    expiry = "permanent" if days == 0 else (
        datetime.date.today() + datetime.timedelta(days=days)).isoformat()
    payload = f"{LIC._PRODUCT}:{fingerprint}:{expiry}"
    h = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:16], "big")
    sig = pow(h, _D, LIC._RSA_N)
    raw = sig.to_bytes(128, "big") + payload.encode()
    b32 = base64.b32encode(raw).decode().rstrip("=").lower()
    return "-".join(b32[i:i + 5] for i in range(0, len(b32), 5))


# --------------------------------------------------------------------------

def test_cross_machine_pack():
    """A. 跨机器加密包: 卖家用买家指纹加密, 买家能解, 别人不能。"""
    if not _HAS_KEY:
        skip("跨机器加密包", "无私钥(公开仓库模式)")
        return
    buyer_key = _sign("b" * 32, days=0)         # 买家的授权 key
    buyer_fp = "c" * 32                          # 买家的机器指纹
    model_id = "premium-model"
    seller_fp = LIC.fingerprint()                # 卖家(当前机器)

    # 卖家打包: 显式用买家指纹派生密钥
    k1 = LIC.derive_pack_key(buyer_key, model_id, fp=buyer_fp)
    blob = LIC.encrypt_bytes(b"model-bytes-here", k1)

    # 买家解密: load 路径用买家自己的指纹(=同一指纹)
    k2 = LIC.derive_pack_key(buyer_key, model_id)   # 在买家机器上=买家指纹
    # 本机不是买家机器 -> 用显式指纹模拟买家
    k2 = LIC.derive_pack_key(buyer_key, model_id, fp=buyer_fp)
    ok("买家能解开自己买的包", LIC.decrypt_bytes(blob, k2) == b"model-bytes-here")

    # 旧 bug 复现: 用卖家指纹加密 -> 买家解不开(证明修复是必要的)
    k_old = LIC.derive_pack_key(buyer_key, model_id, fp=seller_fp)
    blob_old = LIC.encrypt_bytes(b"x", k_old)
    try:
        LIC.decrypt_bytes(blob_old, k2)
        ok("旧 bug 已修(卖家指纹加密的包买家解不开)", False)
    except ValueError:
        ok("旧 bug 行为确认(卖家指纹加密 -> 买家解不开)", True)

    # 卖家自己(指纹不同)也解不开 —— 包只属于买家
    k_seller = LIC.derive_pack_key(buyer_key, model_id)   # 卖家本机指纹
    try:
        LIC.decrypt_bytes(blob, k_seller)
        ok("卖家本人也解不开买家专属包", False)
    except ValueError:
        ok("卖家本人也解不开买家专属包", True)

    # 换了机器(指纹不同)的买家 key 也解不开
    k_other = LIC.derive_pack_key(buyer_key, model_id, fp="d" * 32)
    try:
        LIC.decrypt_bytes(blob, k_other)
        ok("同 key 换机器解不开", False)
    except ValueError:
        ok("同 key 换机器解不开", True)


def test_save_load_cross_machine():
    """A2. 端到端: save_acorn(key@fp) -> 换指纹加载失败 -> 换回成功。"""
    if not _HAS_KEY:
        skip("端到端跨机加密包", "无私钥(公开仓库模式)")
        return
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "premium.acorn")
    buyer_fp = "f" * 32                           # 买家的机器指纹
    buyer_key = _sign(buyer_fp, days=0)          # 买家的授权 key(绑定其指纹)
    cfg = {"arch": "tinygpt", "name": "premium-model"}
    specs = [{"name": "w", "dtype": "fp32", "shape": [2],
              "data": np.asarray([1.0, 2.0], dtype="float32").tobytes(),
              "scales": None}]
    PK.save_acorn(path, cfg, specs, [], encrypt_key=f"{buyer_key}@{buyer_fp}")
    hdr_len = None
    with open(path, "rb") as f:
        raw = f.read(64)
    assert raw[:8] == PK.MAGIC
    del raw

    orig_fp = LIC.fingerprint
    lic_path = LIC._license_path()
    saved = open(lic_path).read() if os.path.exists(lic_path) else None
    tmp = tempfile.mkdtemp()
    seeds_path = _write_test_seeds(tmp)      # 测试种子(对当前源码签名)
    old_seeds = INT._SEEDS_FILE
    try:
        INT._SEEDS_FILE = seeds_path         # 启用自检(付费资产路径要求)
        # 激活买家 key(在其"机器"上), 测后恢复
        with open(lic_path, "w") as f:
            f.write(buyer_key)
        # 买家机器
        LIC.fingerprint = lambda: buyer_fp
        d = PK.load_acorn_full(path)
        ok("买家(指纹匹配)加载成功",
           float(d["tensors"]["w"][0]) == 1.0)
        # 别的机器
        LIC.fingerprint = lambda: "9" * 32
        try:
            PK.load_acorn_full(path)
            ok("他机加载被拒", False)
        except ValueError as e:
            ok("他机加载被拒", "解密失败" in str(e) or "授权" in str(e))
    finally:
        INT._SEEDS_FILE = old_seeds
        LIC.fingerprint = orig_fp
        if saved is not None:
            with open(lic_path, "w") as f:
                f.write(saved)
        elif os.path.exists(lic_path):
            os.remove(lic_path)
        os.remove(path)
        shutil_rmtmp(tmp)


def test_license_tamper_breaks_integrity():
    """B/D. 改 license.py 一个字节 -> 种子哈希不匹配 -> require_integrity 拒绝。"""
    if not _HAS_KEY:
        skip("篡改 license.py 被自检拒绝", "无私钥(公开仓库模式)")
        return
    tmp = tempfile.mkdtemp()
    seeds_path = _write_test_seeds(tmp)
    lic_path = os.path.join(INT._pkg_dir(), "license.py")
    with open(lic_path, "rb") as f:
        original = f.read()
    old_seeds = INT._SEEDS_FILE
    try:
        INT._SEEDS_FILE = seeds_path
        ok("干净状态下自检通过", INT.require_integrity("测试") is True)
        # 篡改 license.py(加一个无害空格 -> 哈希变)
        tampered = original.replace(b"def fingerprint", b"def ingerprint", 1)
        assert tampered != original
        with open(lic_path, "wb") as f:
            f.write(tampered)
        try:
            INT.require_integrity("测试")
            ok("篡改 license.py 被自检拒绝", False)
        except RuntimeError as e:
            ok("篡改 license.py 被自检拒绝",
               "license.py" in str(e), str(e)[:60])
    finally:
        with open(lic_path, "wb") as f:
            f.write(original)
        # license.py 已恢复 -> 在种子仍启用的状态下再验一次应通过
        ok("恢复后自检重新通过", INT.require_integrity("测试") is True)
        INT._SEEDS_FILE = old_seeds
        shutil_rmtmp(tmp)


def test_seeds_signature():
    """B2. 改种子文件里的哈希(不重新签名) -> 验签拒绝。"""
    if not _HAS_KEY:
        skip("种子验签", "无私钥(公开仓库模式)")
        return
    tmp = tempfile.mkdtemp()
    seeds_path = _write_test_seeds(tmp)
    old = INT._SEEDS_FILE
    try:
        with open(seeds_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # 篡改一条哈希(签名不再匹配)
        first = next(iter(data["files"]))
        data["files"][first] = "0" * 16
        with open(seeds_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        INT._SEEDS_FILE = seeds_path
        try:
            INT.require_integrity("测试")
            ok("改种子哈希被验签拒绝", False)
        except RuntimeError as e:
            ok("改种子哈希被验签拒绝", "签名" in str(e), str(e)[:50])
        # 伪造全新签名(没有私钥 -> 用错"私钥"签)
        data2 = {"version": 1, "files": data["files"]}
        canonical = json.dumps(data2, sort_keys=True, ensure_ascii=True).encode()
        h = int.from_bytes(hashlib.sha256(canonical).digest()[:16], "big")
        fake_sig = pow(h, 12345, LIC._RSA_N)
        data2["sig"] = base64.b64encode(fake_sig.to_bytes(128, "big")).decode()
        with open(seeds_path, "w", encoding="utf-8") as f:
            json.dump(data2, f)
        try:
            INT.require_integrity("测试")
            ok("伪造种子签名被拒", False)
        except RuntimeError as e:
            ok("伪造种子签名被拒", "签名" in str(e))
    finally:
        INT._SEEDS_FILE = old
        shutil_rmtmp(tmp)


def test_missing_seeds_blocks_paid_assets():
    """C. 删种子文件冒充开发模式 -> 付费资产路径拒绝。"""
    old = INT._SEEDS_FILE
    INT._SEEDS_FILE = os.path.join(tempfile.mkdtemp(), "nope.json")
    try:
        try:
            INT.require_integrity("加密模型包")
            ok("无种子时付费资产被拒", False)
        except RuntimeError as e:
            ok("无种子时付费资产被拒", "完整性自检" in str(e))
        # 而普通推理不受影响(非严格检查放行)
        ok("普通路径不受影响", INT.check_integrity(strict=False, quiet=True) is True)
    finally:
        INT._SEEDS_FILE = old


def test_license_module_still_works():
    """授权核心功能不受重构影响。"""
    if not _HAS_KEY:
        skip("授权核心功能", "无私钥(公开仓库模式)")
        return
    key = _sign(LIC.fingerprint(), days=0)
    r = LIC.verify_key(key)
    ok("永久 key 验证", r["valid"] and r["permanent"])
    bad = _sign("0" * 32, days=0)
    ok("他人 key 被拒", not LIC.verify_key(bad)["valid"])
    ok("无 generate_key 能力", not hasattr(LIC, "generate_key")
       and not hasattr(LIC, "sign_key"))


def shutil_rmtmp(tmp):
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.36 授权体系安全回归 v2")
    test_cross_machine_pack()
    test_save_load_cross_machine()
    test_license_tamper_breaks_integrity()
    test_seeds_signature()
    test_missing_seeds_blocks_paid_assets()
    test_license_module_still_works()
    print(f"\n全部通过 ({PASS} 项)")
