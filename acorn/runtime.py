"""
acorn.runtime — 运行时 (L3：加载 / 反量化 / 采样生成)
======================================================
v0.2:
  - prefill / decode 分离 + KV Cache（RUNTIME_PLAN §8 主循环落地）：
    prefill 一次并行填缓存，decode 每 token 只算一行 O(len) 注意力
  - generate_stream(): 流式逐 token 产出（LLM 框架标配体验）
  - top-p（nucleus）采样与 top-k 可组合
  - last_stats 记录 prefill/decode 用时与吞吐，供 bench 使用
  - to_trainable(): 把加载的量化模型包回可训练 TinyGPT（LoRA 微调入口）
"""
from __future__ import annotations

import os
import random
import struct
import time

from . import _autograd as ag
from . import _ops as ops
from .model import TinyGPT, TinyGPTConfig
from .pack import load_acorn


class AcornModel:
    """从 .acorn 文件加载的推理模型。"""

    def __init__(self, config: TinyGPTConfig, plain_params: dict, vocab: list):
        self._model = TinyGPT.__new__(TinyGPT)  # 不重新初始化权重
        self._model.config = config
        self._model.params = plain_params        # 推理: plain 数值 dict
        self._model.adapters = None
        self._model.lora_rank = 0
        self._model.lora_alpha = 0.0
        self._model.itos = list(vocab)
        self._model.stoi = {c: i for i, c in enumerate(vocab)}
        self.config = config
        self.last_stats = None

    # ------------------------------------------------------------------

    def encode(self, text: str):
        return self._model.encode(text)

    def decode(self, ids) -> str:
        return self._model.decode(ids)

    def forward(self, ids):
        """无 cache 全序列数值前向。返回 logits (n, V)。"""
        return self._model.forward(ids, params=self._model.params)

    def forward_infer(self, ids, cache=None):
        return self._model.forward_infer(ids, cache=cache)

    # ------------------------------------------------------------------
    # 生成（KV Cache 主循环）
    # ------------------------------------------------------------------

    def generate_stream(self, prompt: str, max_tokens: int = 80, temperature: float = 0.9,
                        top_k: int = 8, top_p: float = None, seed: int = None):
        """流式生成：逐 token yield 字符片段。

        主循环 = 1 次 prefill + N 次增量 decode（KV Cache 命中）；
        缓存写到 ctx 上限时滑窗重新 prefill（M1 分页 KV 的种子降级策略）。
        """
        rng = random.Random(seed if seed is not None else 0x4C0FFEE)
        m = self._model
        ctx = self.config.ctx
        ids = self.encode(prompt) if prompt else [0]
        all_ids = list(ids)
        t0 = time.time()

        window = ids[-ctx:]
        logits, cache = m.forward_infer(window)          # prefill
        prefill_t = time.time() - t0
        prefill_len = len(window)

        t1 = time.time()
        n_decode = 0
        for _ in range(max_tokens):
            nid = ops.sample_topk(logits, temperature, top_k, rng, top_p=top_p)
            all_ids.append(nid)
            yield m.decode([nid])
            n_decode += 1
            if cache["len"] >= ctx:
                # 滑窗：丢弃最旧上下文，重新 prefill
                window = all_ids[-ctx:]
                logits, cache = m.forward_infer(window)
            else:
                logits, cache = m.forward_infer([nid], cache=cache)

        decode_t = time.time() - t1
        self.last_stats = {
            "prefill_tokens": prefill_len, "prefill_s": prefill_t,
            "decode_tokens": n_decode, "decode_s": decode_t,
            "decode_tok_per_s": n_decode / max(decode_t, 1e-9),
            "total_s": time.time() - t0,
        }

    def generate(self, prompt: str, max_tokens: int = 80, temperature: float = 0.9,
                 top_k: int = 8, top_p: float = None, seed: int = None) -> str:
        """一次性生成（内部走流式主循环）。"""
        return "".join(self.generate_stream(prompt, max_tokens, temperature,
                                            top_k, top_p, seed))


class LlamaAcornModel:
    """LLaMA 架构的 .acorn 模型（真实模型接入）。"""

    def __init__(self, model, tokenizer=None, eco=None):
        self._llama = model
        self.tokenizer = tokenizer
        self.last_stats = None
        self.eco = None
        if eco:
            from .eco import EcoGovernor
            self.eco = EcoGovernor(eco)

    def set_eco(self, level: str):
        """能效档位: whisper(静音) / balanced(甜点) / turbo(全速)。"""
        if self.eco is None:
            from .eco import EcoGovernor
            self.eco = EcoGovernor(level)
        else:
            self.eco.set_level(level)

    @property
    def config(self):
        return self._llama.config

    def forward(self, ids):
        logits, _ = self._llama.forward(ids)
        return logits

    def generate_stream(self, prompt: str = "", max_tokens: int = 64,
                        temperature: float = 0.8, top_k: int = 40,
                        top_p: float = None, seed: int = None):
        ids = self.tokenizer.encode(prompt) if (self.tokenizer and prompt) else []
        if not ids:
            ids = [self._llama.config.bos_token_id]
        import time
        t0 = time.time()
        n = 0
        for nid in self._llama.generate_stream(ids, max_tokens, temperature,
                                               top_k, top_p, seed):
            n += 1
            if self.eco is not None:
                self.eco.on_token()
            yield nid
        self.last_stats = {"decode_tokens": n, "decode_s": time.time() - t0,
                           "decode_tok_per_s": n / max(time.time() - t0, 1e-9)}

    def generate_chat(self, prompt: str, max_tokens: int = 128,
                      temperature: float = 0.7, top_k: int = 40,
                      top_p: float = None, repetition: float = 1.15,
                      frequency: float = 0.0, presence: float = 0.0,
                      system: str = None, seed: int = None,
                      speculative: bool = False, max_draft: int = 4,
                      family: str = None):
        """对话式生成（Instruct 模型的正确打开方式）。

        自动: ChatML/Llama3 模板 + 重复惩罚 + 停止序列
        可选: 投机解码（speculative=True, 重复文本/代码可提速 1.5-3x）
        返回 (assistant_text, stats)
        """
        import random
        import time as _time
        from . import chat as _chat

        rng = random.Random(seed if seed is not None else 0x4C0FFEE)
        tok = self.tokenizer
        fam = family or _chat.detect_family(tok.special.keys() if tok else None)
        prefix = _chat.apply_template(prompt, fam, system=system, tokenizer=tok)
        ids = tok.encode(prefix, allow_special=True) if tok else [1]
        bos = self._llama.config.bos_token_id
        if fam == "chatml":
            pass  # ChatML 不需要 BOS
        all_ids = list(ids)

        stopper = _chat.Stopper(_chat.chat_stop_ids(tok, fam), tokenizer=tok)
        t0 = _time.time()
        n_out = 0
        n_fwd = 0

        if speculative:
            # 投机解码（贪心验证; 温度强制 0 以保证与验证一致）
            # 注意: 不预发射首 token —— speculative_step 自己产出/验证它
            from .speculative import speculative_step
            graphed0 = hasattr(self._llama, "g_ready") and self._llama.g_ready
            if graphed0:
                # CUDA Graph 模型: prompt 用 graph 逐 token 预填（不碰 eager,
                # 避免 cublas 工作区重分配作废图内指针）
                last_logits = None
                for i, t in enumerate(all_ids):
                    last_logits = self._llama.graph_decode(int(t), i)
                cache = None
            else:
                last_logits, cache = self._llama.forward(all_ids)
                n_fwd += 1
                cache["hist"] = list(all_ids)
            last_emitted = None
            while n_out < max_tokens:
                accepted, cache, last_logits, _k = speculative_step(
                    self._llama, cache, last_logits, max_draft=max_draft)
                n_fwd += 1
                for a in accepted[:max_tokens - n_out]:
                    all_ids.append(a)
                    cache["hist"].append(a)
                    n_out += 1
                    last_emitted = a
                    if stopper.check(a):
                        break
                if last_emitted is not None and stopper.check(last_emitted):
                    break
        else:
            from .chat import sample_with_penalties
            # GPU CUDA-Graph 快速路径: 图已构建则全程回放（零发射开销）;
            # prompt 同样走 graph 预填（绝不能先跑 eager —— 会重分配 cublas
            # 工作区, 作废图内固化指针 -> replay 崩溃, 已实测踩坑）
            graphed = hasattr(self._llama, "g_ready") and self._llama.g_ready
            if graphed:
                lg = None
                for i, t in enumerate(all_ids):
                    lg = self._llama.graph_decode(int(t), i)
                n_fwd += len(all_ids)
                cache = None
            else:
                lg, cache = self._llama.forward(all_ids)
                n_fwd += 1
            while n_out < max_tokens:
                nid = sample_with_penalties(lg, all_ids, temperature, top_k, top_p,
                                            repetition, frequency, presence, rng)
                all_ids.append(nid)
                n_out += 1
                if self.eco is not None:
                    self.eco.on_token()
                if stopper.check(nid):
                    break
                if graphed:
                    lg = self._llama.graph_decode(nid, len(all_ids) - 1)
                else:
                    lg, cache = self._llama.forward([nid], cache)
                n_fwd += 1

        dt = _time.time() - t0
        out_ids = all_ids[len(ids):]
        out_ids = stopper.trim(out_ids)
        text = tok.decode(out_ids) if tok else str(out_ids)
        stats = {"tokens": len(out_ids), "seconds": dt,
                 "tok_per_s": len(out_ids) / max(dt, 1e-9),
                 "forwards": n_fwd,
                 "accept_rate": len(out_ids) / max(n_fwd, 1)}
        return text, stats

    def generate(self, prompt: str = "", max_tokens: int = 64,
                 temperature: float = 0.8, top_k: int = 40,
                 top_p: float = None, seed: int = None):
        out = []
        for nid in self.generate_stream(prompt, max_tokens, temperature, top_k,
                                        top_p, seed):
            out.append(nid)
        return out

    def decode(self, ids):
        return self.tokenizer.decode(ids) if self.tokenizer else " ".join(map(str, ids))

    def num_params(self):
        return self._llama.num_params()

    def resident_bytes(self):
        return self._llama.resident_bytes()


def load(path: str, tokenizer_path: str = None, kv_cache_kind: str = "fp32",
         ctx: int = None, eco: str = None, device: str = None) -> AcornModel:
    """加载 .acorn 文件为可推理模型（按 arch 自动分派）。

    kv_cache_kind: KV 缓存精度 "fp32" | "int8"（int8 ≈ ¼ 内存，长上下文推荐）
    ctx: 上下文上限覆盖（缩小可显著降低 KV 预分配）
    eco: 能效档位 "whisper"(静音) | "balanced"(甜点) | "turbo"(全速)
    """
    config_dict, tensors, vocab = load_acorn(path)
    arch = config_dict.get("arch", "tinygpt")
    # v2: 读取内嵌段（tokenizer / 多模态 / 训练状态）—— 一个文件 = 一个完整模型
    embedded = {}
    try:
        from .pack import load_acorn_full
        full = load_acorn_full(path)
        embedded = {k: full.get(k) for k in
                    ("tokenizer_bytes", "multimodal_bytes", "training_state",
                     "training_meta", "model_info", "version")}
    except Exception:
        embedded = {}
    if arch == "llama":
        from .llama import LlamaConfig, LlamaModel
        config = LlamaConfig.from_dict(config_dict)
        tok = None
        if tokenizer_path:
            from .tokenizer import load_tokenizer
            tok = load_tokenizer(tokenizer_path)
        elif embedded.get("tokenizer_bytes"):
            # .acorn v2: 内嵌 tokenizer —— 不再需要外部 tokenizer.json
            from .tokenizer import load_tokenizer_bytes
            tok = load_tokenizer_bytes(embedded["tokenizer_bytes"])
        if device == "cuda":
            config._ctx_override = ctx
            inner = None
            # 优先: int4 权重常驻显存 + 自研 CUDA 内核（省 8x 显存）
            try:
                from .gpu_model import TorchInt4LlamaModel
                inner = TorchInt4LlamaModel(config, tensors)
            except Exception as e:
                print(f"  [gpu] int4 GPU 路径不可用({e}), 回退 fp32")
            if inner is None:
                from .gpu import TorchLlamaModel, cuda_available
                if not cuda_available():
                    raise RuntimeError("CUDA 不可用（检查 torch 版本）")
                inner = TorchLlamaModel(config, tensors)
                try:
                    inner.build_decode_graph(ctx=ctx or 2048)
                except Exception as e:
                    print(f"  [gpu] CUDA Graph 构建失败({e}), 回退 eager")
        else:
            inner = LlamaModel(config, tensors, layout="acorn",
                               kv_cache_kind=kv_cache_kind, ctx=ctx)
        model = LlamaAcornModel(inner, tok, eco=eco)
        # 多模态: 优先 .acorn v2 内嵌段, 其次外置旁挂 <模型>.mm
        mm_blob = embedded.get("multimodal_bytes")
        if mm_blob:
            try:
                model.mm = _load_multimodal_bytes(inner, tok, mm_blob)
                print(f"  [mm] 多模态已启用(内嵌于 .acorn) "
                      f"(图像 token={model.mm.image_token_id})")
            except Exception as e:
                print(f"  [mm] 内嵌多模态加载失败({e}), 按纯文本模型使用")
        else:
            mm_path = _find_mm_sidecar(path)
            if mm_path:
                try:
                    model.mm = _load_multimodal(inner, tok, mm_path)
                    print(f"  [mm] 多模态已启用: {os.path.basename(mm_path)} "
                          f"(图像 token={model.mm.image_token_id})")
                except Exception as e:
                    print(f"  [mm] 旁挂文件加载失败({e}), 按纯文本模型使用")
        return model
    config = TinyGPTConfig.from_dict(config_dict)
    return AcornModel(config, tensors, vocab)


def _find_mm_sidecar(model_path: str):
    """找多模态旁挂文件: <path>.mm 或 <同名>.mm"""
    base = os.path.splitext(model_path)[0]
    for cand in (model_path + ".mm", base + ".mm"):
        if os.path.exists(cand):
            return cand
    return None


def _load_multimodal(inner, tok, mm_path: str):
    """加载 .mm 旁挂 -> MultimodalModel。"""
    from .vision import load_mm_sidecar
    with open(mm_path, "rb") as f:
        blob = f.read()
    return _load_multimodal_bytes(inner, tok, blob)


def _load_multimodal_bytes(inner, tok, blob: bytes):
    """从 .mm 内容(字节)加载多模态 -> MultimodalModel。"""
    from .vision import (VisionTower, Projector, MultimodalModel,
                         load_mm_sidecar)
    import os as _os
    import tempfile as _tf
    fd, tmp = _tf.mkstemp(suffix=".mm")
    try:
        with _os.fdopen(fd, "wb") as f:
            f.write(blob)
        cfg, params = load_mm_sidecar(tmp)
    finally:
        try:
            _os.remove(tmp)
        except OSError:
            pass
    vcfg = cfg.get("vision", {})
    pcfg = cfg.get("projector", {})
    image_token = cfg.get("image_token", "<image>")
    image_token_id = None
    if tok is not None:
        sp = getattr(tok, "special", {}) or {}
        if image_token in sp:
            image_token_id = sp[image_token]
        else:
            vocab = getattr(tok, "vocab", {}) or {}
            if image_token in vocab:
                image_token_id = vocab[image_token]
    if image_token_id is None:
        raise RuntimeError(
            f"词表里没有图像占位 token {image_token!r}"
            f"（转换时需保证该 token 存在）")
    vision = VisionTower(vcfg, params)
    proj = Projector(pcfg, params)
    return MultimodalModel(inner, vision, proj, image_token_id,
                           select=cfg.get("select", "all"),
                           mean=cfg.get("mean"), std=cfg.get("std"),
                           image_token_text=image_token)


def load_streaming(path: str, max_resident_layers: int = 2,
                   tokenizer_path: str = None):
    """层流式加载：内存常驻仅少数层，模型文件常驻磁盘。

    适合"内存 < 模型大小"的场景（如 4GB 内存跑 7B）。
    返回 LlamaAcornModel（其 resident_bytes 反映实际常驻内存）。
    """
    from .llama import LlamaConfig, LlamaModel
    from .stream import LayerStore

    store = LayerStore(path)
    store.max_resident = max_resident_layers * 8      # 每层约 7-8 个张量
    with open(path, "rb") as f:
        raw = f.read(14)                       # magic(8) + version(2) + header_len(4)
        n = struct.unpack(">I", raw[10:14])[0]
        import json as _json
        header = _json.loads(f.read(n).decode("utf-8"))
    config = LlamaConfig.from_dict(header["model"])
    tok = None
    if tokenizer_path:
        from .tokenizer import load_tokenizer
        tok = load_tokenizer(tokenizer_path)
    model = LlamaModel(config, {}, layout="acorn", store=store)
    return LlamaAcornModel(model, tok)


def to_trainable(acorn_model: AcornModel) -> TinyGPT:
    """把推理模型包回可训练形态（参数 Node 化，requires_grad=True）。
    LoRA 微调入口：to_trainable -> inject_lora -> train。"""
    m = TinyGPT.__new__(TinyGPT)
    m.config = acorn_model.config
    m.params = {name: ag.Node(w) for name, w in acorn_model._model.params.items()}
    m.adapters = None
    m.lora_rank = 0
    m.lora_alpha = 0.0
    m.itos = acorn_model._model.itos
    m.stoi = acorn_model._model.stoi
    return m
