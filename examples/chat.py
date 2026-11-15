"""
chat.py — 和你本地的 AI 聊天（Acorn 交互式聊天室）

安装后可直接用:  acorn chat
本文件是包内实现 (acorn.chat_cli) 的薄封装, 便于源码树直接运行。

用法:
    python examples/chat.py                     # 自动选模型, 静音模式
    python examples/chat.py --model-dir ./qwen3-8b
    python examples/chat.py --auto-convert      # 目录里是 safetensors 就地转换
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from acorn.chat_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
