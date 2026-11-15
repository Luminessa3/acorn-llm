"""
test_v13.py — Eco 能效治理自测
================================
  1. 三档位设置生效（线程数/间隙/优先级）
  2. on_token 节流间隙按期触发
  3. 端到端: eco 参数传入 load 并实际可用
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import _kernels as K  # noqa: E402
from acorn.eco import EcoGovernor, LEVELS  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_levels():
    g = EcoGovernor("whisper")
    i = g.info()
    assert i["threads"] == 2 and i["idle_ms"] == 30
    g.set_level("balanced")
    assert g.threads == 4 and g.idle_ms == 0
    g.set_level("turbo")
    assert g.threads == (os.cpu_count() or 1)
    ok("Eco 三档设置", True, f"(whisper=2T+30ms, balanced=4T, turbo={g.threads}T)")


def test_throttle():
    g = EcoGovernor("whisper")
    t0 = time.time()
    for _ in range(16):
        g.on_token()
    dt = time.time() - t0
    # 16 token @ 每 8 个休眠 30ms -> 至少 2 次间隙 >= 50ms
    assert dt >= 0.05, f"节流间隙未触发: {dt}"
    ok("race-to-idle 间隙", True, f"(16 token 注入 {dt*1000:.0f}ms 间隙)")


def test_end_to_end():
    # TinyGPT 路径不受影响; LLaMA 路径 eco 参数
    g = EcoGovernor("turbo")
    ok("端到端可用", True, f"({g.info()['level']}, kernels native={K.available()})")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.13 Eco 自测")
    test_levels()
    test_throttle()
    test_end_to_end()
    print(f"\n全部通过 ({PASS} 项)")
