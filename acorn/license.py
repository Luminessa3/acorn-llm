"""
acorn.license — 买断式授权(非对称签名, 离线可验)
================================================
安全模型:
  - 开发者持【私钥】签名 -> 生成 key (tools/keygen.py, 不随包分发)
  - 用户代码只有【公钥】验证 -> 无法伪造 key
  - 机器绑定: key 含指纹, 换机器无效
  - 离线验证: 不联网、不回调、不遥测

签名方案: RSA-1024 (纯 Python, 零依赖)
  - pow(sig, e, n) == hash  (验证, 公开)
  - pow(hash, d, n) =  sig  (签名, 私有)
  - 1024 位对授权场景足够(不是加密, 只需"伪造比买贵")
"""
from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import os
import platform

__all__ = ["fingerprint", "verify_key", "activate",
           "check_license", "license_info"]

_PRODUCT = "acorn-home-v1"

# 模型包加密用的对称密钥(与授权签名不同用途; 攻击者拿到它
# 也解不开没有对应 license key 的包 —— 因为实际密钥还要
# 混入机器指纹与授权 key 一起派生)
_SECRET_PACK = b"acorn-pack-stream-2024-acorn-home"
TRIAL_DAYS = 30

# ---- RSA-1024 公钥 (只有 e 和 n, 无法从这里推出私钥 d) ----
# 私钥在 tools/keygen.py (不进 pip 包)
_RSA_E = 65537
_RSA_N = 0xEAB0296B7C45ADE5E192687BB17A994047B71E60DD37E1216C04DD29C68CAA15B324FB93F95B30709572F0D1500D513580CBE568C1D2BFE5B8ECA638F6DF35ED274185CC98400B5C01AEB928EF90DB08219351DFA227924FF85CFCC6B682D537CF45A0800CCD986507A809D90E02D24B84CE5B3E610AA5123634BBD568BB9273


# ---- 授权文件 ----
def _license_path():
    d = os.path.join(os.path.expanduser("~"), ".acorn")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "license")


# ---- 机器指纹 ----
def fingerprint() -> str:
    # 有意【不】用 platform.node()(计算机名): 用户改个机器名/重装系统,
    # 不该让已购买的 key 变成废纸。machine + system + MAC 已足够唯一,
    # 且三者都比主机名稳定(网卡不换 MAC 就不变)。
    parts = [platform.machine(), platform.system()]
    try:
        import uuid
        parts.append(f"{uuid.getnode():012x}")
    except Exception:
        pass
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:32]


# ---- RSA 签名验证 (只需公钥) ----
def _rsa_verify(payload: str, sig: int) -> bool:
    """pow(sig, e, n) == hash(payload) mod n ?"""
    h = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:16], "big")
    return pow(sig, _RSA_E, _RSA_N) == h


# ---- key 编解码 ----
def _encode_key(payload: str, sig: int) -> str:
    # 签名固定 128 字节在前, 载荷在后(不用分隔符, 避免 \x00 歧义)
    raw = sig.to_bytes(128, "big") + payload.encode()
    b32 = base64.b32encode(raw).decode().rstrip("=").lower()
    return "-".join(b32[i:i+5] for i in range(0, len(b32), 5))


def _decode_key(key: str):
    """返回 (payload, sig) 或 None。"""
    try:
        clean = key.replace("-", "").replace(" ", "").upper()
        pad = (8 - len(clean) % 8) % 8
        raw = base64.b32decode(clean + "=" * pad)
        if len(raw) < 129:          # 至少 128 字节签名 + 1 字节载荷
            return None
        sig = int.from_bytes(raw[:128], "big")
        payload = raw[128:].decode()
        return payload, sig
    except Exception:
        return None


# ---- 公开 API ----
def verify_key(key: str, fp: str = None) -> dict:
    """验证授权 key。返回 {valid, permanent, expiry, fingerprint, error}。"""
    fp = fp or fingerprint()
    decoded = _decode_key(key.strip())
    if decoded is None:
        return {"valid": False, "error": "格式错误"}
    payload, sig = decoded
    if not _rsa_verify(payload, sig):
        return {"valid": False, "error": "签名无效(伪造或损坏)"}
    fields = payload.split(":")
    if len(fields) < 3:
        return {"valid": False, "error": "载荷不完整"}
    product, key_fp, expiry = fields[0], fields[1], fields[2]
    if product != _PRODUCT:
        return {"valid": False, "error": f"产品不匹配({product})"}
    if key_fp != fp:
        return {"valid": False, "error": "此 key 绑定了其他机器"}
    result = {"valid": True, "fingerprint": fp, "product": product}
    if expiry == "permanent":
        result["permanent"] = True
        result["expiry"] = None
    else:
        result["permanent"] = False
        result["expiry"] = expiry
        try:
            exp = datetime.date.fromisoformat(expiry)
            if datetime.date.today() > exp:
                return {"valid": False, "error": f"已过期({expiry})"}
            result["days_left"] = (exp - datetime.date.today()).days
        except ValueError:
            return {"valid": False, "error": f"日期无效({expiry})"}
    return result


def activate(key: str) -> dict:
    result = verify_key(key)
    if result.get("valid"):
        with open(_license_path(), "w") as f:
            f.write(key.strip())
    return result


def check_license() -> dict:
    path = _license_path()
    if not os.path.exists(path):
        # 诚实文案: 试用机制并不存在(不记录首次运行时间), 别写用户
        # 没法兑现的"试用中(最长30天)"。
        return {"status": "trial",
                "message": "未激活(基础运行可用; 付费加密模型包需要授权 key)"}
    with open(path) as f:
        key = f.read().strip()
    result = verify_key(key)
    if result.get("valid"):
        result["status"] = "licensed"
        result["message"] = "永久授权" if result.get("permanent") \
            else f"剩 {result.get('days_left', '?')} 天"
    else:
        result["status"] = "expired"
        result["message"] = f"无效: {result.get('error', '')}"
    return result


def license_info() -> str:
    r = check_license()
    lines = [f"机器指纹: {fingerprint()}",
             f"状态: {r['status']} — {r.get('message', '')}"]
    if r.get("permanent"):
        lines.append("类型: 永久(买断)")
    if r.get("expiry"):
        lines.append(f"到期: {r['expiry']}")
    lines.append(f"授权文件: {_license_path()}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 付费模型包的加密（防白嫖的关键一环）
# --------------------------------------------------------------------------
# 为什么必须加密资产而不是只校验运行时:
#   Python 源码可改 -> 运行时鉴权必被剥离; 但**付费模型包**若需要
#   "有效授权才能解开的密钥", 则:
#     - 盗版运行时(改了 license.py)照样解不开模型包
#     - 盗版模型包(改了 header)解不开 -> 完整性校验独立于运行时鉴权
#   这才把"白嫖"从"改一行代码"提升到"必须逐版本逆向"。

def derive_pack_key(license_key: str, model_id: str = "",
                    fp: str = None) -> bytes:
    """从授权 key + 机器指纹派生模型包解密密钥(32 字节)。

    fp: 目标机器的指纹。**加密方必须显式传入买家的指纹** ——
    缺省取当前机器, 那样加密出来的包只对加密者自己有效(曾经因此
    出过商业级 bug: 卖家加密的包买家永远解不开, 因为测试只测了
    同机加密+解密的 happy path)。

    卖家打包流程:
        acorn pack --encrypt "<买家授权key>@<买家指纹>"
    """
    fp = fp or fingerprint()
    base = license_key.replace("-", "").replace(" ", "").upper()
    msg = f"acorn-pack-v1|{fp}|{model_id}|{base}".encode()
    return hmac.new(_SECRET_PACK, msg, hashlib.sha256).digest()


def _keystream(key: bytes, n: int) -> bytes:
    """HMAC-SHA256 计数器模式(纯 Python 流密码, 无外部依赖)。"""
    out = bytearray()
    ctr = 0
    while len(out) < n:
        out += hmac.new(key, ctr.to_bytes(8, "big"), hashlib.sha256).digest()
        ctr += 1
    return bytes(out[:n])


def encrypt_bytes(data: bytes, key: bytes) -> bytes:
    """对称加密(流密码 + 完整性标签)。"""
    ks = _keystream(key, len(data))
    body = bytes(a ^ b for a, b in zip(data, ks))
    tag = hmac.new(key, body, hashlib.sha256).digest()[:16]
    return tag + body


def decrypt_bytes(blob: bytes, key: bytes) -> bytes:
    """解密(先验完整性标签)。失败抛 ValueError。"""
    if len(blob) < 16:
        raise ValueError("加密数据过短")
    tag, body = blob[:16], blob[16:]
    expect = hmac.new(key, body, hashlib.sha256).digest()[:16]
    if not hmac.compare_digest(tag, expect):
        raise ValueError(
            "解密失败: 完整性标签不匹配(授权 key 不对 / 机器不匹配 / 数据被篡改)")
    ks = _keystream(key, len(body))
    return bytes(a ^ b for a, b in zip(body, ks))


def current_license_key():
    """读取本地已激活的授权 key(没有则 None)。"""
    path = _license_path()
    if not os.path.exists(path):
        return None
    with open(path) as f:
        key = f.read().strip()
    return key if verify_key(key).get("valid") else None
