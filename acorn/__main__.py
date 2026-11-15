"""
acorn.__main__ — 命令行入口
============================
    python -m acorn train  --steps 200 --out hello.acorn
    python -m acorn run    --model hello.acorn --prompt "Acorn: " --tokens 90 --stream
    python -m acorn bench  --model hello.acorn
    python -m acorn lora   --model hello.acorn --corpus my.txt --steps 60 --out tuned.acorn
"""
from __future__ import annotations

import argparse
import os
import sys


def _build_parser() -> argparse.ArgumentParser:
    import acorn
    ap = argparse.ArgumentParser(prog="acorn",
                                 description="Acorn Framework - Big models. Tiny footprint.")
    ap.add_argument("-v", "--version", action="version",
                    version=f"acorn {acorn.__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="环境体检: Python/NumPy/内存/磁盘/模型库/授权 一条命令全查")

    lic = sub.add_parser("license", help="授权管理(激活/查看状态)")
    lic.add_argument("--key", type=str, default=None, help="输入授权 key 激活")
    lic.add_argument("--fingerprint", action="store_true", help="只显示机器指纹")

    t = sub.add_parser("train", help="训练 TinyGPT 并打包为 .acorn")
    t.add_argument("--steps", type=int, default=200)
    t.add_argument("--corpus", type=str, default=None, help="训练语料文件（默认内置）")
    t.add_argument("--out", type=str, default="model.acorn")

    r = sub.add_parser("run", help="加载 .acorn 并生成")
    r.add_argument("--model", type=str, required=True)
    r.add_argument("--prompt", type=str, default="Acorn: ")
    r.add_argument("--tokens", type=int, default=80)
    r.add_argument("--temp", type=float, default=0.7)
    r.add_argument("--top-k", type=int, default=4)
    r.add_argument("--top-p", type=float, default=None)
    r.add_argument("--stream", action="store_true", help="流式逐 token 打印")

    b = sub.add_parser("bench", help="性能基准")
    b.add_argument("--model", type=str, required=True)
    b.add_argument("--tokens", type=int, default=64)

    l = sub.add_parser("lora", help="LoRA 微调（真实模型 .acorn -> 合并 -> 独立完整模型）")
    l.add_argument("--model", type=str, required=True)
    l.add_argument("--corpus", type=str, required=True)
    l.add_argument("--steps", type=int, default=60)
    l.add_argument("--rank", type=int, default=8)
    l.add_argument("--alpha", type=float, default=16.0)
    l.add_argument("--ctx", type=int, default=32, help="训练序列长度")
    l.add_argument("--out", type=str, default="",
                   help="输出 .acorn 路径(默认: 基座同目录的 <基座名>-tuned.acorn)")

    pk = sub.add_parser("pack", help="把模型打包成【单个】.acorn 文件（内嵌 tokenizer/多模态）")
    pk.add_argument("--src", type=str, default=None,
                    help="已有 .acorn（会把 tokenizer/多模态合并进去）")
    pk.add_argument("--out", type=str, required=True, help="输出 .acorn 路径")
    pk.add_argument("--tokenizer", type=str, default=None,
                    help="tokenizer.json（要内嵌进单文件）")
    pk.add_argument("--vision", type=str, default=None,
                    help="多模态 .mm 旁挂（要内嵌进单文件）")
    pk.add_argument("--crc", action="store_true", help="为每张量记 crc32（损坏检测）")
    pk.add_argument("--sign", action="store_true",
                    help="添加发布者签名（防投毒; 加载时自动验签）")

    ins = sub.add_parser("inspect", help="查看 .acorn 文件内部结构")
    ins.add_argument("path", type=str)
    ins.add_argument("--verify", action="store_true", help="全量 crc32 校验")

    sh = sub.add_parser("shrink", help="把模型变小（剪枝 FFN / 丢层）+ 质量报告")
    sh.add_argument("--model", type=str, required=True, help="输入 .acorn")
    sh.add_argument("--out", type=str, required=True, help="输出 .acorn（更小）")
    sh.add_argument("--target-mb", type=float, default=None,
                    help="目标体积(MB)：自动搜剪枝/丢层组合")
    sh.add_argument("--prune-ffn", type=float, default=0.0,
                    help="FFN 神经元剪枝比例(0~0.9)")
    sh.add_argument("--drop-layers", type=int, default=0,
                    help="丢多少层(从最冗余的开始)")
    sh.add_argument("--report", action="store_true", help="输出质量报告(KL/top1)")
    sh.add_argument("--calib", type=int, default=8, help="校准样本数")
    sh.add_argument("--score", choices=("act", "weight"), default="act",
                    help="重要性打分: act=激活感知(默认,推荐) / weight=纯权重幅度")

    say = sub.add_parser("say", help="一句话提问, 直接输出答案(本地模型)")
    say.add_argument("prompt", type=str, help="要问的问题")
    say.add_argument("--model-dir", type=str, default=None, help="模型目录")
    say.add_argument("--max-tokens", type=int, default=256, help="回答上限")
    say.add_argument("--temperature", type=float, default=0.0,
                     help="采样温度(默认 0 = 贪心, 同一问题同一答案)")
    say.add_argument("--stream", action="store_true", help="逐字输出")
    say.add_argument("--json", action="store_true", help="输出 JSON")

    pl = sub.add_parser("pull", help="一键下载模型并转成 .acorn（装完即用）")
    pl.add_argument("name", type=str, nargs="?", default=None,
                    help="模型名(如 Qwen2.5-0.5B-Instruct)")
    pl.add_argument("--list", action="store_true", help="列出可用模型")
    pl.add_argument("--repo", type=str, default=None,
                    help="任意 ModelScope 模型(组织/仓库)")
    pl.add_argument("--dir", type=str, default="models", help="存放目录")
    pl.add_argument("--no-convert", action="store_true", help="只下载不转换")

    c = sub.add_parser("convert", help="safetensors -> .acorn（真实 LLaMA 模型转换）")
    c.add_argument("--src", type=str, required=True, help="model.safetensors 路径")
    c.add_argument("--out", type=str, required=True, help="输出 .acorn 路径")
    c.add_argument("--config", type=str, default=None,
                   help="HF config.json（给定时自动读取全部超参，最可靠）")
    c.add_argument("--layers", type=int, default=32)
    c.add_argument("--dim", type=int, default=4096)
    c.add_argument("--heads", type=int, default=32)
    c.add_argument("--kv-heads", type=int, default=8)
    c.add_argument("--ffn", type=int, default=11008)
    c.add_argument("--vocab", type=int, default=32000)
    c.add_argument("--ctx", type=int, default=4096)
    c.add_argument("--rope-theta", type=float, default=10000.0,
                   help="RoPE 基数（Qwen2/3 为 1e6!）")
    c.add_argument("--qk-norm", action="store_true",
                   help="Qwen3 系: q/k 逐头 RMSNorm")
    c.add_argument("--no-quant", action="store_true", help="不量化（保留 fp32）")
    c.add_argument("--vision-src", type=str, default=None,
                   help="多模态: 视觉塔/投影器权重来源(safetensors 文件或目录)")
    c.add_argument("--vision-out", type=str, default=None,
                   help="多模态: .mm 旁挂输出路径(默认 <out>.mm)")
    c.add_argument("--vision-preset", type=str, default="llava",
                   choices=["llava", "gemma3", "clip"],
                   help="视觉塔命名预设")
    c.add_argument("--vision-image-token", type=str, default="<image>",
                   help="词表里的图像占位 token")
    c.add_argument("--vision-select", type=str, default="all",
                   help="选取视觉 token: all 或整数(均匀抽样)")

    sv = sub.add_parser("serve", help="本地 OpenAI 兼容 API 服务")
    sv.add_argument("--model-dir", default=None)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=11435,
                   help="监听端口(默认 11435; Ollama 用 11434)")
    sv.add_argument("--eco", default="whisper",
                    choices=["whisper", "balanced", "turbo"])
    sv.add_argument("--gpu", action="store_true")
    sv.add_argument("--ctx", type=int, default=4096)
    sv.add_argument("--model-name", default=None)
    sv.add_argument("--auto-convert", action="store_true")

    ch = sub.add_parser("chat", help="交互式 TUI 聊天（本地 AI）")
    ch.add_argument("--model-dir", default=None, help="模型目录")
    ch.add_argument("--auto-convert", action="store_true", help="safetensors 自动转换")
    ch.add_argument("--eco", default="whisper",
                    choices=["whisper", "balanced", "turbo"])
    ch.add_argument("--system", default=None, help="系统提示词")
    ch.add_argument("--gpu", action="store_true", help="使用 CUDA 后端")
    ch.add_argument("--raw", action="store_true", help="原始输出")
    ch.add_argument("--max-tokens", type=int, default=4096,
                    help="单轮回答 token 上限（默认 4096）")
    ch.add_argument("--ctx", type=int, default=4096)

    rl = sub.add_parser("run-llama", help="加载转换后的 LLaMA .acorn 并生成")
    rl.add_argument("--model", type=str, required=True)
    rl.add_argument("--tokenizer", type=str, default=None)
    rl.add_argument("--prompt", type=str, default="")
    rl.add_argument("--tokens", type=int, default=64)
    rl.add_argument("--temp", type=float, default=0.8)
    rl.add_argument("--top-k", type=int, default=40)
    rl.add_argument("--top-p", type=float, default=None)
    rl.add_argument("--stream", action="store_true")
    return ap


def _pack_merge(src_path: str, out_path: str, tokenizer_path=None,
                vision_path=None, crc=False):
    """把 tokenizer / 多模态旁挂合并进 .acorn（追加数据区尾部, 不重写权重）。

    header 里的 offset 相对【数据区起点】, 所以新段直接追加在数据区末尾即可 ——
    只需重写 header + 追加字节, 权重部分不动(4GB 模型也很快)。
    """
    import json
    import os
    import struct
    import zlib
    from acorn.pack import MAGIC, load_acorn_full

    full = load_acorn_full(src_path)
    header = full["header"]
    with open(src_path, "rb") as f:
        raw = f.read()
    hlen = struct.unpack(">I", raw[10:14])[0]
    data_base = 14 + hlen
    blob = bytearray(raw[data_base:])

    def add_section(data: bytes, key: str):
        if not data:
            return
        header[key] = {"offset": len(blob), "nbytes": len(data)}
        blob.extend(data)

    if tokenizer_path:
        with open(tokenizer_path, "rb") as f:
            add_section(f.read(), "tokenizer")
    if vision_path:
        with open(vision_path, "rb") as f:
            add_section(f.read(), "multimodal")

    if crc:
        for e in header["tensors"]:
            off, nb = e["offset"], e["data_nbytes"]
            e["crc32"] = zlib.crc32(bytes(blob[off:off + nb])) & 0xFFFFFFFF

    hj = json.dumps(header, ensure_ascii=True).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(">H", 2))
        f.write(struct.pack(">I", len(hj)))
        f.write(hj)
        f.write(bytes(blob))
    return out_path


def _inspect(path: str, verify: bool = False):
    import os
    from acorn.pack import load_acorn_full
    full = load_acorn_full(path, verify=verify)
    h = full["header"]
    size = os.path.getsize(path)
    print(f"文件: {path}")
    print(f"  大小: {size/1e6:.1f} MB | 格式 v{full['version']} | arch="
          f"{full['config'].get('arch', '?')}")
    ts = h.get("tensors", [])
    tot = 0
    by_dtype = {}
    for e in ts:
        nb = e["data_nbytes"] + e["scales_nbytes"]
        tot += nb
        by_dtype[e["dtype"]] = by_dtype.get(e["dtype"], 0) + nb
    print(f"  张量: {len(ts)} 个, 合计 {tot/1e6:.1f} MB")
    for dt, nb in sorted(by_dtype.items(), key=lambda kv: -kv[1]):
        print(f"    {dt:6s}: {nb/1e6:8.1f} MB")
    print("  内嵌段:")
    for key, label in (("tokenizer", "tokenizer "), ("multimodal", "multimodal"),
                       ("training", "training  ")):
        sec = h.get(key)
        print(f"    {label}: {'有 (' + str(sec['nbytes']) + ' B)' if sec else '无'}")
    if full.get("model_info"):
        print(f"  model_info: {full['model_info']}")
    if full.get("training_meta"):
        print(f"  training_meta: {full['training_meta']}")
    if verify:
        print("  crc32 校验: 全部通过")
    return 0


def _cmd_shrink(args):
    """acorn shrink: 把模型变小 + 质量报告。"""
    import importlib
    import os
    import time
    PK = importlib.import_module("acorn.pack")
    SH = importlib.import_module("acorn.shrink")
    LM = importlib.import_module("acorn.llama")

    t0 = time.time()
    cfg, tensors, vocab = PK.load_acorn(args.model)
    size0 = os.path.getsize(args.model)
    print(f"  [shrink] 输入 {size0/1e6:.1f} MB")

    # tokenizer(校准编码用; 找不到就退回固定 id 序列)
    tok = None
    try:
        from acorn.tokenizer import load_tokenizer
        tp = os.path.join(os.path.dirname(os.path.abspath(args.model)),
                          "tokenizer.json")
        if os.path.exists(tp):
            tok = load_tokenizer(tp)
    except Exception:
        pass

    prune = args.prune_ffn
    drop_n = args.drop_layers
    if args.target_mb:
        sizes = {}
        for name, v in tensors.items():
            nb = getattr(v, "nbytes", None)
            sizes[name] = nb() if callable(nb) else (nb or 0)
        plan = SH.plan_shrink(sizes, args.target_mb * 1e6,
                              cfg.get("n_layers", 0),
                              cfg.get("ffn_dim", cfg.get("intermediate_size", 0)),
                              cfg.get("d_model", 0))
        if plan is None:
            print(f"  [shrink] 目标 {args.target_mb} MB 不可达（需要更激进的裁剪）")
            return 1
        prune = plan["prune_ffn"]
        drop_n = plan["drop_layers"]
        print(f"  [shrink] 目标方案: 剪枝 {prune:.0%} + 丢 {drop_n} 层 "
              f"(预计 {plan['bytes']/1e6:.0f} MB)")

    # 校准模型(激活统计 / 冗余度 / 质量报告共用)
    model = LM.LlamaModel(LM.LlamaConfig.from_dict(cfg), tensors,
                          layout="acorn", kv_cache_kind="fp32", ctx=512)

    # 激活感知重要性: 在校准语料上统计 E[|act_j|]
    act_scores = None
    if args.score == "act" and prune > 0:
        calib_texts = SH.CALIB_CORPUS.replace("。", "。\n").splitlines()
        if tok is not None:
            ids_list = [tok.encode(t, allow_special=True)
                        for t in calib_texts if t.strip()][:max(16, args.calib)]
        else:
            ids_list = [[151644, 872, 198, 16, 10, 99663, 11, 104, 113, 57091]]
        print(f"  [shrink] 激活感知校准({len(ids_list)} 条)…", flush=True)
        act_scores = SH.ffn_act_scores(model, ids_list)
        print(f"  [shrink] 打分: E[|act_j|] × ||down_j||  (quality-aware)")

    # 丢哪些层: 用"残差改变量"排序, 改量小的最冗余
    drop_layers = []
    if drop_n > 0:
        red = SH.layer_redundancy(model, [151644, 872, 198, 16, 10])
        red_sorted = sorted(red, key=lambda r: r["rel_change"])
        drop_layers = [r["layer"] for r in red_sorted[:drop_n]]
        print("  [shrink] 冗余度(残差改变量)最小层: "
              + ", ".join(f"{r['layer']}({r['rel_change']:.3f})"
                          for r in red_sorted[:drop_n]))

    new_tensors, new_cfg, report = SH.shrink(tensors, cfg, prune_ffn=prune,
                                             drop_layers=drop_layers,
                                             act_scores=act_scores)
    # 写回容器(沿用原文件的 section)
    specs = []
    for name, v in new_tensors.items():
        if hasattr(v, "packed") and hasattr(v, "scales"):
            specs.append({"name": name, "dtype": "int4", "shape": list(v.shape),
                          "data": v.packed, "scales": list(v.scales),
                          "layout": "blocks",
                          "gatherable": bool(getattr(v, "gatherable", False))})
        else:
            import numpy as np
            arr = np.asarray(v, dtype="float32")
            specs.append({"name": name, "dtype": "fp32",
                          "shape": list(arr.shape),
                          "data": arr.tobytes(), "scales": None})
    # 保留原文件的内嵌段(tokenizer / 多模态)
    try:
        full = PK.load_acorn_full(args.model)
        tok_bytes = full.get("tokenizer_bytes")
        mm_bytes = full.get("multimodal_bytes")
    except Exception:
        tok_bytes = mm_bytes = None
    PK.save_acorn(args.out, new_cfg, specs, vocab=vocab,
                  tokenizer_bytes=tok_bytes, multimodal_bytes=mm_bytes)
    size1 = os.path.getsize(args.out)
    print(f"  [shrink] 输出 {size1/1e6:.1f} MB "
          f"(省 {(1-size1/max(size0,1))*100:.1f}%)  用时 {time.time()-t0:.0f}s")

    if args.report:
        calib = ["请用一句话介绍中国的首都。",
                 "写一个 Python 函数计算斐波那契数列。",
                 "解释什么是量子纠缠。",
                 "给出一个提高学习效率的建议。",
                 "什么是大语言模型？",
                 "用 Python 写一个二分查找。",
                 "介绍一下杭州。",
                 "简述 photosynthesis 的过程。"]
        calib = calib[:max(1, args.calib)]
        corpus = SH.CALIB_CORPUS
        m2 = LM.LlamaModel(LM.LlamaConfig.from_dict(new_cfg), new_tensors,
                            layout="acorn", kv_cache_kind="fp32", ctx=512)
        rep = SH.quality_report(model, m2, calib, tok, corpus=corpus)
        print(f"  [shrink] 质量报告: KL={rep['kl']:.3f}  "
              f"top1 一致率={rep['top1_agreement']*100:.0f}%  (n={rep['n']})")
        if "ppl_before" in rep:
            b, a = rep["ppl_before"], rep["ppl_after"]
            print(f"  [shrink] 困惑度: {b:.3f} -> {a:.3f}  "
                  f"(质量损失 {(a/b-1)*100:+.1f}%)")
    return 0


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = _build_parser().parse_args(argv)

    # doctor: 环境体检(自身不能被兜底翻译——它就是翻译器)
    if args.cmd == "doctor":
        from .diagnostics import doctor as _doctor
        return _doctor()

    try:
        return _dispatch(args)
    except SystemExit:
        raise                      # 受控退出(向导等), 不翻译
    except KeyboardInterrupt:
        print("\n[acorn] 已中断")
        return 130
    except BaseException as exc:   # noqa: BLE001 —— A5: 失败可见 + 建议
        from .diagnostics import report
        return report(exc, args.cmd)


def _dispatch(args) -> int:
    if args.cmd == "train":
        import acorn
        corpus = None
        if args.corpus:
            with open(args.corpus, "r", encoding="utf-8") as f:
                corpus = f.read()
        model = acorn.train(steps=args.steps, corpus=corpus)
        acorn.pack(model, args.out)
        print(f"  -> {args.out} 就绪。试: python -m acorn run --model {args.out}")

    elif args.cmd == "pack":
        if not args.src:
            print("  [acorn] pack 需要 --src（已有 .acorn）")
            return 1
        _pack_merge(args.src, args.out, args.tokenizer, args.vision, args.crc)
        print(f"  -> {args.out} (单文件模型, 含内嵌段)")
        return 0

    elif args.cmd == "inspect":
        return _inspect(args.path, args.verify)

    elif args.cmd == "run":
        import acorn
        m = acorn.load(args.model)
        if args.stream:
            for chunk in m.generate_stream(args.prompt, args.tokens, args.temp,
                                           args.top_k, args.top_p):
                print(chunk, end="", flush=True)
            print()
        else:
            print(m.generate(args.prompt, args.tokens, args.temp,
                             args.top_k, args.top_p))

    elif args.cmd == "say":
        import time
        import acorn
        from acorn.chat_cli import _find_model
        acorn_path, tok_path, _ = _find_model(args.model_dir)
        model = acorn.load(acorn_path, tokenizer_path=tok_path,
                           kv_cache_kind="int8", ctx=2048, eco="balanced")
        t0 = time.time()
        text = ""
        if args.stream:
            # 流式: runtime 的 generate_stream 给 token id, 用增量解码还原文本
            from acorn.tokenizer import ByteStreamDecoder
            tok = getattr(model, "tokenizer", None)
            sd = ByteStreamDecoder(tok) if tok is not None else None
            for nid in model.generate_stream(args.prompt,
                                             max_tokens=args.max_tokens,
                                             temperature=args.temperature):
                piece = sd.feed([nid]) if sd is not None else str(nid)
                text += piece
                sys.stdout.write(piece)
                sys.stdout.flush()
            if sd is not None:
                text += sd.flush()
            sys.stdout.write("\n")
        else:
            # generate_chat: 自动套对话模板(ChatML 等) + 停止序列
            text, _stats = model.generate_chat(args.prompt,
                                               max_tokens=args.max_tokens,
                                               temperature=args.temperature)
        dt = time.time() - t0
        if args.json:
            import json
            print(json.dumps({"prompt": args.prompt, "answer": text,
                              "seconds": round(dt, 2)},
                             ensure_ascii=False))
        elif not args.stream:
            print(text)
        return 0

    elif args.cmd == "license":
        from acorn import license as LIC
        if args.fingerprint:
            print(LIC.fingerprint())
            return 0
        if args.key:
            result = LIC.activate(args.key)
            if result.get("valid"):
                print(f"[ok] 激活成功: {result.get('message', '')}")
            else:
                print(f"[!!] 激活失败: {result.get('error', '')}")
                return 1
        print(LIC.license_info())
        return 0

    elif args.cmd == "pull":
        from acorn.pull import list_models, pull
        if args.list or not args.name:
            print("可用模型(国内直连 ModelScope):\n")
            for m in list_models():
                print(f"  {m['name']:26s} {m['size']:>8s}  内存≈{m['mem']:>6s}"
                      f"  {m['note']}")
            print("\n用法: acorn pull <模型名>   (下载后自动转成 .acorn)")
            return 0
        pull(args.name, dest_dir=args.dir, convert=not args.no_convert,
             repo=args.repo)
        return 0

    elif args.cmd == "bench":
        import acorn
        acorn.bench(acorn.load(args.model), gen_tokens=args.tokens)

    elif args.cmd == "serve":
        from acorn.server import main as serve_main
        argv = ["--host", args.host, "--port", str(args.port),
                "--eco", args.eco, "--ctx", str(args.ctx)]
        if args.model_dir:
            argv += ["--model-dir", args.model_dir]
        if args.model_name:
            argv += ["--model-name", args.model_name]
        if args.gpu:
            argv.append("--gpu")
        if args.auto_convert:
            argv.append("--auto-convert")
        return serve_main(argv)

    elif args.cmd == "chat":
        from acorn.chat_cli import main as chat_main
        argv = ["--model-dir", args.model_dir] if args.model_dir else []
        if args.auto_convert:
            argv.append("--auto-convert")
        argv += ["--eco", args.eco, "--ctx", str(args.ctx),
                 "--max-tokens", str(args.max_tokens)]
        if args.raw:
            argv.append("--raw")      # 仅用户显式要求时才关闭渲染
        if args.gpu:
            argv.append("--gpu")
        if args.system:
            argv += ["--system", args.system]
        return chat_main(argv)

    elif args.cmd == "shrink":
        return _cmd_shrink(args)

    elif args.cmd == "convert":
        import json
        import os
        from acorn import llama as llama_mod
        # 优先读 HF config.json（避免手填超参出错: rope_theta/QK-Norm 等）
        cfg_path = args.config
        if cfg_path is None:
            guess = os.path.join(os.path.dirname(os.path.abspath(args.src)),
                                "config.json")
            if os.path.exists(guess):
                cfg_path = guess
        rope_theta, qk_norm = args.rope_theta, args.qk_norm
        tie = False
        hc = {}
        if cfg_path and os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                hc = json.load(f)
            args.vocab = hc.get("vocab_size", args.vocab)
            args.dim = hc.get("hidden_size", args.dim)
            args.layers = hc.get("num_hidden_layers", args.layers)
            args.heads = hc.get("num_attention_heads", args.heads)
            args.kv_heads = hc.get("num_key_value_heads", args.heads)
            args.ffn = hc.get("intermediate_size", args.ffn)
            rope_theta = hc.get("rope_theta", rope_theta)
            tie = hc.get("tie_word_embeddings", False)
            args.ctx = min(hc.get("max_position_embeddings", args.ctx), 8192)
            print(f"  [acorn] 读取 config: {cfg_path}")
            print(f"         L{args.layers} d{args.dim} H{args.heads} KV{args.kv_heads} "
                  f"ffn{args.ffn} V{args.vocab} rope_theta={rope_theta} "
                  f"tie={tie}")
        # 统一走公共入口(识别 Gemma/Qwen3 等家族特殊字段), CLI 参数可覆盖
        cfg = llama_mod.config_from_hf_json(hc)
        cfg.vocab_size = args.vocab
        cfg.hidden_size = args.dim
        cfg.num_hidden_layers = args.layers
        cfg.num_attention_heads = args.heads
        cfg.num_key_value_heads = args.kv_heads
        cfg.intermediate_size = args.ffn
        cfg.max_position_embeddings = args.ctx
        cfg.rope_theta = rope_theta
        cfg.tie_word_embeddings = tie or cfg.tie_word_embeddings
        if args.qk_norm:
            cfg.qk_norm = True
        # 分片模型 -> 走流式转换（RAM 峰值 ≈ 单张量, 16GB 机器可转 16GB 模型）

        model_dir = os.path.dirname(os.path.abspath(args.src))

        idx_path = os.path.join(model_dir, 'model.safetensors.index.json')

        if os.path.exists(idx_path):

            from acorn.shard import convert_sharded

            convert_sharded(model_dir, args.out, cfg)

        else:

            llama_mod.convert_safetensors(args.src, args.out, cfg,

                                      quantize=not args.no_quant)
        print(f"  -> {args.out}")

        # 多模态: 视觉塔 + projector -> .mm 旁挂(不重写主模型文件)

        if args.vision_src:

            from acorn.multimodal import convert_vision

            mm_out = args.vision_out or (os.path.splitext(args.out)[0] + ".mm")

            select = args.vision_select

            try:

                select = int(select)

            except Exception:

                pass

            convert_vision(args.vision_src, mm_out, preset=args.vision_preset,

                           llm_hidden=args.dim,

                           image_token=args.vision_image_token,

                           select=select)

            print(f"  -> {mm_out}")

    elif args.cmd == "run-llama":
        import acorn
        m = acorn.load(args.model, tokenizer_path=args.tokenizer)
        if args.stream:
            for nid in m.generate_stream(args.prompt, args.tokens, args.temp,
                                         args.top_k, args.top_p):
                print(m.decode([nid]), end="", flush=True)
            print()
        else:
            ids = m.generate(args.prompt, args.tokens, args.temp,
                              args.top_k, args.top_p)
            print(m.decode(ids))

    elif args.cmd == "lora":
        # 真实模型(.acorn)的 LoRA 微调 -> 合并 -> 重新量化 -> 独立完整 .acorn
        import os          # main() 内其他分支也有 import os, 这里需要局部绑定
        from acorn.llama_train import train_lora, save_tuned
        # 默认把产物放在【基座同目录】: 那里就有 tokenizer.json, 且 Web UI
        # 的模型库正好扫这个目录 -> 训练完刷新网页就能直接聊
        out = args.out
        if not out or out == "tuned.acorn":
            base_dir = os.path.dirname(os.path.abspath(args.model))
            base_name = os.path.splitext(os.path.basename(args.model))[0]
            out = os.path.join(base_dir, f"{base_name}-tuned.acorn")
        merged, stats, cfg, vocab = train_lora(
            args.model, corpus_path=args.corpus, steps=args.steps,
            rank=args.rank, alpha=float(getattr(args, "alpha", 16.0)),
            ctx=int(getattr(args, "ctx", 32)))
        # 重新量化成 int4(沿用基座分组) -> 写回 .acorn
        # => 训推一体: 输出即可直接 acorn chat / serve
        save_tuned(out, merged, stats.get("groups", {}), cfg, vocab,
                   tokenizer_bytes=stats.get("tokenizer_bytes"))
        lf, ll = stats.get("loss_first"), stats.get("loss_last")
        if lf is not None and ll is not None:
            print(f"[lora] loss {lf:.4f} -> {ll:.4f}")
        print(f"[lora] 已写出: {out}（独立完整模型, 可直接 acorn chat / serve）")
        print(f"[lora] 想在浏览器里聊它: 启动 acorn serve, 右侧'本地模型库'点'载入'")
        print(f"       （名字带'微调'标记的那一项就是它; 页面会自己发现, 不用手动刷新）")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
