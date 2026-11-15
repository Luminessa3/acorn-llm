"""
acorn.diagnostics — 失败可见 + 可诊断（A5）
==========================================
原则: CLI 里任何异常都必须给出【中文原因 + 一条建议】, 不允许裸 traceback。

两层:
  1. `explain(exc)` —— 已知异常 -> 友好解释(内存/网络/文件损坏/端口/授权/磁盘…)
  2. `report(exc)`  —— 兜底输出: 已知的直接解释; 未知的写错误日志并提示
     `acorn doctor` / 环境变量 ACORN_DEBUG=1 看完整堆栈

`doctor()` —— 环境体检: 一条命令检查 Python/NumPy/编译器/内存/磁盘/
模型库/授权/完整性自检, 每一项都给"现在好不好 + 不好怎么办"。
"""
from __future__ import annotations

import os
import sys
import traceback

__all__ = ["explain", "report", "doctor"]

_LOG_PATH = os.path.join(os.path.expanduser("~"), ".acorn", "last_error.log")


# --------------------------------------------------------------------------
# 已知异常 -> 友好解释
# --------------------------------------------------------------------------

def explain(exc: BaseException, cmd: str = None):
    """把常见异常翻译成"原因 + 建议"(返回 None 表示不认识)。"""
    t = type(exc).__name__
    msg = str(exc)
    low = msg.lower()

    if isinstance(exc, MemoryError):
        return ("内存不足。建议: 换更小的模型(如 acorn pull Qwen2.5-0.5B-Instruct, "
                "约 250MB), 或用 acorn shrink 瘦身现有模型; 关掉大内存程序后再试")

    # ---- 网络 ----
    net_marks = ("connection", "timed out", "timeout", "getaddrinfo",
                 "network", "临时失败", "远程主机", "无法连接", "连接被远")
    if (t in ("URLError", "ConnectionError", "TimeoutError", "SocketTimeout",
              "HTTPError", "ConnectTimeoutError")
            or any(k in low for k in net_marks)
            or any(k in msg for k in net_marks)):
        return ("网络连不上。建议: 检查网络/代理设置后重试"
                "(模型下载走 ModelScope 国内直连, 一般不需要代理); "
                "断网时已下载的模型仍可正常使用")

    # ---- 模型文件损坏 / 不是 .acorn ----
    if "模型文件不完整" in msg:
        return ("模型文件不完整(下载或拷贝被中断)。建议: 删掉这个文件后用 "
                "acorn pull 重新下载; 若从别处拷贝, 请核对文件大小是否一致")
    if "不是 acornpack 文件" in low or "magic 不符" in low:
        return ("这个文件不是有效的 .acorn 模型(可能已损坏、下载不完整, "
                "或者它本来就不是模型文件)。建议: 用 acorn pull 重新下载; "
                "若是从别处拷来的, 请核对文件大小是否一致")
    if ("完整性" in msg and ("签名" in msg or "篡改" in msg)) \
            or "完整性验证失败" in msg:
        return ("模型文件被篡改或损坏(完整性校验失败)。建议: 用 acorn pull "
                "重新下载; 如果这个包是别人给的, 请让对方重新传输")

    # ---- 加密模型包授权 ----
    if "需要有效授权" in msg or "需要运行时完整性自检" in msg \
            or "请先激活" in msg:
        return ("这个是付费加密模型包, 需要有效授权才能加载。建议: "
                "acorn license --key <你的授权key>; "
                "还没有 key 的话, 先用免费模型: acorn pull Qwen2.5-0.5B-Instruct")
    if "模型包解密失败" in msg:
        return ("模型包解密失败: 授权 key 与本机不匹配(加密模型包绑定购买时的"
                "机器)。建议: 在购买时登记的那台机器上使用; 换机请重新购买授权")

    # ---- 模型包版本 ----
    if "超出本版本支持" in msg:
        return ("这个 .acorn 是更新版本的 Acorn 打包的。建议: "
                "pip install --upgrade acorn-llm 后重试")

    # ---- 端口占用 ----
    if ("10048" in msg or "10013" in msg or "address already in use" in low
            or "套接字" in msg and "方式" in msg):
        return ("端口被其他程序占用。建议: acorn serve --port 12400 "
                "(换个端口); 一般情况下 Acorn 会自动顺延端口, 连续 10 个都被占 "
                "才会报这个")

    # ---- 磁盘 ----
    if "no space left" in low or "磁盘空间不足" in low or "space" in low and "0 bytes" in low:
        return "磁盘空间不足。建议: 清理磁盘后重试; 各模型体积见 acorn pull --list"

    # ---- 文件不存在 ----
    if isinstance(exc, FileNotFoundError):
        miss = getattr(exc, "filename", None) or ""
        if "tokenizer" in miss.lower():
            return (f"找不到分词器文件({miss})。建议: 把 tokenizer.json 放到模型"
                    "同目录; 或用 acorn pull 重新下载完整模型")
        return (f"文件不存在: {miss or msg}。建议: 检查路径是否正确; "
                "下载模型见 acorn pull --list")

    # ---- 目录不存在 ----
    if isinstance(exc, NotADirectoryError):
        return f"路径不对(不是目录): {getattr(exc, 'filename', '') or msg}"

    # ---- 权限 ----
    if isinstance(exc, PermissionError) or "拒绝访问" in msg or "permission" in low:
        return ("没有权限访问该文件/端口。建议: 关闭占用它的程序, 或换一个"
                "目录/端口再试")

    # ---- 授权 key 格式 ----
    if "签名无效" in msg or "伪造" in msg:
        return ("授权 key 无效(伪造或损坏)。建议: 核对 key 是否复制完整"
                "(不区分大小写和连字符); 重新索取请提供机器指纹: acorn license")

    # ---- 模型结构不匹配 ----
    if "size is different" in low or "mismatch in its core dimension" in low \
            or "shape" in low and "mismatch" in low:
        return ("模型结构与配置不匹配(常见于手工转换)。建议: 用 "
                "acorn convert --config config.json 重新转换")

    return None


# --------------------------------------------------------------------------
# 兜底输出
# --------------------------------------------------------------------------

def _short_reason(exc: BaseException, limit: int = 200) -> str:
    msg = str(exc).strip().replace("\n", " ")
    return f"{type(exc).__name__}: {msg[:limit]}"


def _write_log(exc: BaseException, cmd: str = None) -> str:
    os.makedirs(os.path.dirname(_LOG_PATH), exist_ok=True)
    with open(_LOG_PATH, "w", encoding="utf-8") as f:
        f.write(f"命令: acorn {cmd or ''}\n")
        if os.environ.get("ACORN_DEBUG"):
            f.write(traceback.format_exc())
        else:
            f.write(traceback.format_exc())
    return _LOG_PATH


def report(exc: BaseException, cmd: str = None) -> int:
    """CLI 兜底异常输出。返回建议的进程退出码(1)。"""
    hint = explain(exc, cmd)
    if hint:
        reason = _short_reason(exc, 160)
        print(f"\n[acorn] ✗ 出错了: {reason}", file=sys.stderr)
        print(f"[acorn] 建议: {hint}", file=sys.stderr)
        print("[acorn] 环境体检: acorn doctor", file=sys.stderr)
        if os.environ.get("ACORN_DEBUG"):
            traceback.print_exc()
        return 1
    # 不认识的异常: 写日志 + 指路
    log = _write_log(exc, cmd)
    print(f"\n[acorn] ✗ 出错了: {_short_reason(exc)}", file=sys.stderr)
    print(f"[acorn] 完整错误已写入: {log}", file=sys.stderr)
    print("[acorn] 建议: 运行 acorn doctor 做环境体检; "
          "重现时设环境变量 ACORN_DEBUG=1 可看完整堆栈", file=sys.stderr)
    return 1


# --------------------------------------------------------------------------
# acorn doctor —— 环境体检
# --------------------------------------------------------------------------

def _mem_total_gb():
    if sys.platform == "win32":
        try:
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return ms.ullTotalPhys / 1024 ** 3, ms.ullAvailPhys / 1024 ** 3
        except Exception:
            return None, None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    return int(ln.split()[1]) / 1024 ** 2, None
    except Exception:
        pass
    return None, None


def _model_library():
    """扫常见模型目录, 返回 (个数, 最大单个体积MB)。"""
    import glob
    home = os.path.expanduser("~")
    roots = [os.path.join(os.getcwd(), "models"),
             os.path.join(home, "acorn-models"),
             os.path.join(home, ".acorn", "models")]
    best = []
    for r in roots:
        if os.path.isdir(r):
            best = glob.glob(os.path.join(r, "**", "*.acorn"), recursive=True)
            break
    if not best:
        return 0, 0.0
    sizes = [os.path.getsize(p) for p in best if os.path.exists(p)]
    return len(sizes), (max(sizes) / 1048576 if sizes else 0.0)


def doctor() -> int:
    rows = []          # (名称, 是否OK, 现状, 建议)
    ok_all = True

    # Python 版本
    v = sys.version_info
    py_ok = v >= (3, 9)
    ok_all &= py_ok
    rows.append(("Python ≥ 3.9", py_ok, f"{v.major}.{v.minor}.{v.micro}",
                 "" if py_ok else "请安装 Python 3.9+"))

    # NumPy
    try:
        import numpy as _np
        np_ok = True
        np_v = _np.__version__
    except Exception:
        np_ok, np_v = False, ""
    ok_all &= np_ok
    rows.append(("NumPy(真实模型必需)", np_ok, np_v or "未安装",
                 "" if np_ok else "pip install 'acorn-llm[fast]'"))

    # C 编译器(AVX2 内核)
    import shutil
    cc = shutil.which("gcc") or shutil.which("cl") or shutil.which("cc")
    rows.append(("C 编译器(AVX2 内核, 可选)", bool(cc),
                 cc or "未找到(自动回退 NumPy 路径)", ""))

    # 内存
    total, avail = _mem_total_gb()
    if total:
        mem_ok = total >= 4
        rows.append(("内存 ≥ 4GB(0.5B 模型建议 ≥ 4GB, 8B 建议 ≥ 16GB)",
                     mem_ok, f"共 {total:.1f} GB" +
                     (f" / 可用 {avail:.1f} GB" if avail else ""),
                     "" if mem_ok else "内存偏小: 请用 0.5B 模型 + acorn shrink"))
    else:
        rows.append(("内存", True, "无法检测(不影响使用)", ""))

    # 磁盘
    try:
        du = shutil.disk_usage(os.getcwd())
        free_gb = du.free / 1024 ** 3
        disk_ok = free_gb >= 2
        rows.append(("磁盘剩余 ≥ 2GB", disk_ok, f"{free_gb:.1f} GB",
                     "" if disk_ok else "空间不足, 下载模型会失败"))
    except Exception:
        pass

    # 模型库
    n_models, max_mb = _model_library()
    rows.append(("本地模型库", n_models > 0,
                 f"{n_models} 个 .acorn" if n_models else "未找到",
                 "" if n_models else "acorn pull Qwen2.5-0.5B-Instruct "
                                     "(免费, 约 250MB)"))

    # 授权
    from .license import check_license
    lic = check_license()
    rows.append(("授权", lic.get("status") == "licensed", lic.get("message", ""),
                 "" if lic.get("status") == "licensed"
                 else "付费加密模型包需要授权; 免费模型不受影响"))

    # 完整性自检
    from . import integrity as INT
    enabled = INT.seeds_enabled()
    integ_ok = True
    if enabled:
        integ_ok = INT.check_integrity(strict=False, quiet=True)
    rows.append(("完整性自检(官方构建)", enabled,
                 "已启用且通过" if enabled and integ_ok
                 else ("已启用但有文件被改" if enabled else "未启用(源码安装)"),
                 "" if (enabled and integ_ok)
                 else ("pip install --force-reinstall acorn-llm" if enabled else "")))

    # 输出
    print("acorn doctor — 环境体检")
    print("=" * 64)
    for name, is_ok, now, advice in rows:
        tag = "✓" if is_ok else "✗"
        print(f" [{tag}] {name}: {now}")
        if advice and not is_ok:
            print(f"       ↳ 建议: {advice}")
    print("=" * 64)
    n_bad = sum(1 for r in rows if not r[1])
    if n_bad == 0:
        print("全部正常 ✓ 遇到具体问题再运行: acorn doctor 不够时, "
              "设 ACORN_DEBUG=1 重现一次")
        return 0
    print(f"{n_bad} 项需要注意(见上)。把本页截图/复制发给我们可加速排查。")
    return 1 if ok_all is False and all(not r[1] for r in rows) else 0
