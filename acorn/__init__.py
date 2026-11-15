"""
acorn — Big models. Tiny footprint. 芥子纳须弥。
==================================================
以小搏大的 AI 运行与训练框架。

三行核心 API:
    model = acorn.train(steps=200)     # 训练
    acorn.pack(model, "m.acorn")       # INT4 量化打包
    model = acorn.load("m.acorn")      # 加载 -> generate / generate_stream

v0.7: Qwen3-8B 上机 (QK-Norm 架构 + 多分片流式转换, 16GB RAM 跑 8B)
v0.6: 投机解码 (Prompt-Lookup, 1.3-1.7x, 金标准验证) / Chat 模板+重复惩罚+停止序列
v0.5: 真实模型端到端 (Qwen2.5-0.5B 实跑) / KV Cache int8 / 结构化剪枝+稀疏内核 /
      Qwen QKV-bias 支持
v0.4: 真实模型接入 (safetensors/转换器/LLaMA 架构/BPE) / AutoBit 混合位宽 /
      层流式加载 (常驻省 19x)
v0.3: 原生 int4 内核 (AVX2 + 常驻线程池) / 压缩态常驻 (0.5B/参数) / 嵌入表 gather
v0.2: RoPE / KV Cache / 流式生成 / top-p / LoRA / 梯度裁剪 / 余弦调度 / CLI / bench

    python -m acorn train|run|bench|lora --help

计划: PLAN.md / RUNTIME_PLAN.md
"""
from __future__ import annotations

__version__ = "0.11.23"

from . import _ops as _ops  # noqa: F401  (内部)
from .model import TinyGPT, TinyGPTConfig
from .train import train, AdamW
from .pack import pack_model, quantize_int4_channelwise, dequantize_int4
from .runtime import AcornModel, load, to_trainable
from . import lora  # noqa: F401  (acorn.lora.inject_lora / merge_lora / stats)
from .bench import bench  # noqa: F401
from . import autobit  # noqa: F401  (acorn.autobit 敏感度/位宽计划)
from . import llama as llama_mod  # noqa: F401  (acorn.llama 真实模型转换)
from . import tokenizer as tokenizer_mod  # noqa: F401  (BPE 分词器)


def pack(model, path: str, verbose: bool = True) -> dict:
    """量化打包模型到 .acorn 文件（train/pack/load 三件套之二）。"""
    return pack_model(model, path, verbose=verbose)


__all__ = [
    "TinyGPT", "TinyGPTConfig",
    "train", "AdamW",
    "pack", "pack_model",
    "quantize_int4_channelwise", "dequantize_int4",
    "AcornModel", "load", "to_trainable",
    "lora", "bench", "autobit", "llama_mod", "tokenizer_mod",
    "__version__",
]
