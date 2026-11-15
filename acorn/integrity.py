"""
acorn.integrity — 运行时完整性自检（v2: 种子文件 + RSA 签名）
==========================================================
目的与边界（诚实说明）:
  Python 源码可编辑 -> 纯 Python 鉴权永远可以被"读懂源码的人"绕过。
  本模块的目标是**抬高绕过成本**, 让"改一行就白嫖"变成"要理解整个
  授权体系并逐处伪造签名":

    1. 构建官方 wheel 时, 对关键源码文件算哈希, 生成种子文件
       `acorn/_integrity_seeds.json`, 并用**发布私钥**签名。
    2. 运行时加载种子文件 -> 先验签名(公钥在 license.py, 私钥不发布)
       -> 再逐文件比对哈希。
    3. 付费资产(加密模型包)加载时**强制**自检通过。

  防住的攻击:
    - 改 license.py / pack.py / tokenizer.py 等任何受保护文件
      -> 哈希不匹配 -> 拒绝
    - 改种子文件里的哈希来适配篡改 -> 种子签名无效 -> 拒绝
    - 伪造种子签名 -> 需要发布私钥(不在 pip 包里) -> 不可行
    - 删掉种子文件冒充"开发模式" -> 付费资产路径要求种子必须存在
      且启用 -> 拒绝

  防不住的攻击（诚实）:
    - 同时篡改代码**和** CPython 解释器本身(让 hash/pow 返回假值)
    - 买家自己解包付费模型再分发明文(一切内容 DRM 的共同极限)

  种子文件随**版本**分发: 每个 wheel 的种子与该版本的文件一一对应,
  升级版本会带上新种子, 不会把老用户的付费包锁死。
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys

__all__ = ["check_integrity", "integrity_report", "INTEGRITY_SEEDS",
           "require_integrity", "seeds_enabled", "generate_seeds"]

# 运行时的种子文件路径(官方 wheel 构建时生成; 源码开发时可 monkeypatch)
_SEEDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "_integrity_seeds.json")

# 兼容旧接口: 直接注入的种子(测试/开发用)。优先级低于种子文件。
INTEGRITY_SEEDS: dict = {}

# 受保护的文件(构建时全部纳入种子; 运行时逐一比对)
PROTECTED_FILES = (
    "license.py",        # 授权验证与模型包密钥派生
    "pack.py",           # 容器读写/加密包解密入口
    "integrity.py",      # 本模块(自引用)
    "jinja.py",          # 对话模板渲染
    "tokenizer.py",      # 分词器
    "_ops.py",           # 数值算子
    "_autograd.py",      # 训练反向图
    os.path.join("_kernels", "acorn_int4.c"),   # C 内核源码
)


def _pkg_dir():
    return os.path.dirname(os.path.abspath(__file__))


def _file_sha(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return None


def _pubkey():
    from . import license as LIC
    return LIC._RSA_N, LIC._RSA_E


def _verify_seeds_signature(data: dict):
    """用发布公钥验种子文件的签名。失败抛 RuntimeError。"""
    n, e = _pubkey()
    sig_b64 = data.get("sig", "")
    try:
        sig = int.from_bytes(base64.b64decode(sig_b64), "big")
    except Exception:
        raise RuntimeError("完整性种子文件签名格式无效")
    canonical = json.dumps({"files": data.get("files", {}),
                            "version": data.get("version", 1)},
                           sort_keys=True, ensure_ascii=True).encode("utf-8")
    h = int.from_bytes(hashlib.sha256(canonical).digest()[:16], "big")
    if pow(sig, e, n) != h:
        raise RuntimeError(
            "完整性种子文件签名无效(种子被篡改或来自非官方构建)")


def _load_seeds():
    """加载并验签种子文件。

    返回 {相对路径: sha16}; 文件不存在返回 None(未启用);
    验签失败/文件损坏抛 RuntimeError(硬错误, 不静默)。
    """
    path = _SEEDS_FILE
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        raise RuntimeError(f"完整性种子文件损坏: {e}")
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise RuntimeError("完整性种子文件格式无效")
    _verify_seeds_signature(data)
    return data["files"]


def seeds_enabled() -> bool:
    """当前运行时是否启用了完整性自检(种子文件存在且签名有效)。"""
    try:
        return _load_seeds() is not None
    except RuntimeError:
        return False


def integrity_report():
    """返回 {文件: (期望, 实际, 是否匹配)}。种子未启用时返回空表。"""
    out = {}
    base = _pkg_dir()
    seeds = INTEGRITY_SEEDS
    if not seeds:
        try:
            seeds = _load_seeds() or {}
        except RuntimeError as e:
            # 签名无效属于硬错误: 报告里标注, 由 check_integrity 决定阻断
            return {"<seeds>": ("valid-signature", str(e), False)}
    for rel, expect in seeds.items():
        path = os.path.join(base, rel)
        actual = _file_sha(path)
        out[rel] = (expect, actual, actual == expect)
    return out


def check_integrity(strict=False, quiet=False):
    """运行时自检。

    strict=False(默认): 发现篡改 -> 打印警告, 返回 False(不阻断推理)
    strict=True:          发现篡改 -> 抛异常(付费功能应调用这个)

    返回 True = 通过(或未启用自检)
    """
    report = integrity_report()
    if not report:
        if not quiet:
            print("[acorn] 完整性自检未启用(源码安装模式)", file=sys.stderr)
        return True
    bad = []
    for rel, (expect, actual, ok) in report.items():
        if not ok:
            bad.append(rel)
    if not bad:
        return True
    msg = ("[acorn] 检测到运行时文件被修改: " + ", ".join(bad) +
           "\n[acorn] 这可能意味着授权模块被篡改，付费功能将被拒绝。"
           "\n[acorn] 如需修复请重新安装: pip install --force-reinstall acorn-llm")
    if strict:
        raise RuntimeError(msg)
    if not quiet:
        print(msg, file=sys.stderr)
    return False


def require_integrity(feature="付费功能"):
    """付费资产入口守卫: 自检未启用 / 种子签名无效 / 文件被改 -> 抛异常。

    与 check_integrity(strict=True) 的区别: 这里**要求自检必须启用** ——
    删掉种子文件冒充开发模式的路也堵上。
    """
    seeds = _load_seeds()          # 验签失败/损坏 -> 直接抛 RuntimeError
    if seeds is None:
        raise RuntimeError(
            f"{feature}需要运行时完整性自检, 但当前环境未启用"
            "(缺少完整性种子文件)。请使用官方 PyPI 安装包: "
            "pip install --force-reinstall acorn-llm")
    report = integrity_report()
    bad = [rel for rel, (_e, _a, ok) in report.items() if not ok]
    if bad:
        raise RuntimeError(
            f"{feature}被拒绝: 运行时文件与官方构建不一致({', '.join(bad)})。"
            "这可能意味着授权模块被篡改; 如需修复请重新安装"
            " pip install --force-reinstall acorn-llm")
    return True


def require_licensed(feature="付费功能"):
    """付费功能入口守卫: 未授权或被篡改 -> 抛异常。"""
    from . import license as LIC
    require_integrity(feature)
    st = LIC.check_license()
    if st.get("status") != "licensed":
        raise RuntimeError(
            f"{feature}需要有效授权(当前: {st.get('message', st.get('status'))})。"
            f"请执行: acorn license --key <你的授权key>")
    return True


# --------------------------------------------------------------------------
# 构建侧: 生成种子文件(发布脚本调用; 需要发布私钥)
# --------------------------------------------------------------------------

def generate_seeds(private_key: int, out_path: str = None,
                   pkg_dir: str = None) -> str:
    """对受保护文件算哈希并用发布私钥签名, 写种子文件。

    供官方构建脚本使用(私钥只在开发者手里, 不随 pip 分发)。
    返回种子文件路径。
    """
    base = pkg_dir or _pkg_dir()
    files = {}
    for rel in PROTECTED_FILES:
        sha = _file_sha(os.path.join(base, rel))
        if sha is None:
            raise RuntimeError(f"受保护文件缺失: {rel}")
        files[rel.replace("\\", "/")] = sha
    data = {"version": 1, "files": files}
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=True).encode("utf-8")
    h = int.from_bytes(hashlib.sha256(canonical).digest()[:16], "big")
    sig = pow(h, private_key, _pubkey()[0])
    data["sig"] = base64.b64encode(sig.to_bytes(128, "big")).decode()
    out_path = out_path or os.path.join(base, "_integrity_seeds.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=True)
    return out_path
