"""
acorn.eco — 能效治理器（性能/瓦特, 风扇静音）
===============================================
行业现状: 所有推理框架都卷 tok/s, 没人管"每瓦 token"。
实测（int4 GEMV, 带宽受限负载）:

    线程    延迟     CPU时间/调用    能效(调用/CPU秒)
     1     5.29ms      5.47ms          183        <- 最省电
     4     2.24ms      6.64ms          151        <- 甜点: 2.4x 速度, 几乎不多耗电
    16     1.74ms      7.03ms          142        <- 比单线程多烧 29% 电

含义: decode 是带宽受限的 -> 加线程很快边际递减, 但 CPU 时间(发热)
近乎线性增长。16 线程的风扇轰鸣只换来最后 30% 速度。

三档治理:
  whisper  2 线程 + 节流间隙   -> 风扇几乎不转, ~50% 速度, 最高每瓦 token
  balanced 4 线程             -> 甜点: 2.4x 速度, 能效仅降 17%
  turbo    全部核（默认）      -> 最高速度, 最多发热

外加 race-to-idle: 每 N 个 token 插入短暂 sleep, 让 CPU 进入深度 C-state
（间歇负载的风扇曲线远低于持续满载）。
"""
from __future__ import annotations

import os
import time

from . import _kernels as K

LEVELS = {
    "whisper":  {"threads": 2,  "idle_ms": 30, "note": "静音: ~50% 速度, 最高每瓦"},
    "balanced": {"threads": 4,  "idle_ms": 0,  "note": "甜点: 2.4x 速度, 能效 -17%"},
    "turbo":    {"threads": 0,  "idle_ms": 0,  "note": "全速: 0=自动(全部核)"},
}


class EcoGovernor:
    """能效治理: 线程数 + 节流间隙 + 进程优先级。"""

    def __init__(self, level: str = "turbo"):
        self.set_level(level)
        self.tokens_since_idle = 0

    def set_level(self, level: str):
        if level not in LEVELS:
            raise ValueError(f"未知档位 {level}; 可选 {list(LEVELS)}")
        self.level = level
        cfg = LEVELS[level]
        n = cfg["threads"] or (os.cpu_count() or 1)
        K.set_threads(n)
        self.threads = n
        self.idle_ms = cfg["idle_ms"]
        self._set_priority(level)

    def _set_priority(self, level):
        """whisper 档降低进程优先级, 不抢占系统其它任务（辅助静音）。"""
        try:
            import ctypes
            p = ctypes.windll.kernel32.GetCurrentProcess()
            BELOW_NORMAL = 0x00004000
            NORMAL = 0x00000020
            prio = BELOW_NORMAL if level == "whisper" else NORMAL
            ctypes.windll.kernel32.SetPriorityInformation = None  # 占位
            # 实际用 SetProcessPriority? Windows 是 SetPriorityClass:
            ctypes.windll.kernel32.SetPriorityClass(p, prio)
        except Exception:
            pass                      # 非 Windows / 权限不足时忽略

    def on_token(self):
        """每生成一个 token 调用; 按需注入 race-to-idle 间隙。"""
        self.tokens_since_idle += 1
        if self.idle_ms and self.tokens_since_idle >= 8:
            time.sleep(self.idle_ms / 1000.0)
            self.tokens_since_idle = 0

    def info(self):
        c = LEVELS[self.level]
        return {"level": self.level, "threads": self.threads,
                "idle_ms": self.idle_ms, "note": c["note"]}
