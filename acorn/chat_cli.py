"""
acorn.chat_cli — 交互式 TUI 聊天（安装后 `acorn chat` 即可使用）
==============================================================
打包进 wheel, 因此 pip install acorn-llm 后全球用户都能直接:

    acorn chat                          # 自动寻找本地模型
    acorn chat --model-dir ./qwen3-8b    # 指定模型目录
    acorn chat --model-dir ./qwen3-8b --auto-convert   # 权重是 safetensors 就地转换

模型目录要求:
    x.acorn        (Acorn INT4 格式, 可由 acorn convert 生成)
    tokenizer.json (HF BPE 词表)
若目录里只有 *.safetensors, 会自动读取 config.json 转换出 .acorn。
"""
from __future__ import annotations

import os
import sys

__all__ = ["main"]


def _default_dirs():
    """候选模型目录（按优先级）。"""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = []
    env = os.environ.get("ACORN_MODEL_DIR")
    if env:
        cands.append(env)
    cwd = os.getcwd()
    cands += [
        os.path.join(cwd, "models", "Qwen3-8B"),
        os.path.join(cwd, "models", "Qwen2.5-0.5B"),
        os.path.join(cwd, "models", "qwen"),
        os.path.join(cwd, "model"),
        os.path.join(os.path.expanduser("~"), ".cache", "acorn", "model"),
        os.path.join(here, "models"),
    ]
    return [c for c in cands if os.path.isdir(c)]


def _no_model_guide(dirs=None):
    """没有模型时给"下一步做什么"(中文, 不超过 3 条命令)。"""
    msg = ["未找到可用的本地模型。三步开始：",
           "  1) 直接下载一个(国内直连, 自动转成 .acorn):",
           "       acorn pull Qwen2.5-0.5B-Instruct        # 约 1GB, 最快上手",
           "  2) 看看还有哪些模型:",
           "       acorn pull --list",
           "  3) 已有 .acorn 文件?  指定目录:",
           "       acorn chat --model-dir <目录>            # 目录里需有 *.acorn + tokenizer.json"]
    if dirs:
        msg.insert(1, f"     (已找过: {', '.join(dirs)})")
    return "\n".join(msg)


def _find_model(model_dir=None, auto_convert=False):
    """返回 (acorn_path, tokenizer_path, config_dict)。"""
    import json
    dirs = [model_dir] if model_dir else _default_dirs()
    if not dirs:
        raise SystemExit(_no_model_guide())
    for d in dirs:
        if not os.path.isdir(d):
            continue
        st_files = [f for f in os.listdir(d) if f.endswith(".acorn")]
        tok = os.path.join(d, "tokenizer.json")
        if st_files and os.path.exists(tok):
            return os.path.join(d, st_files[0]), tok, None
        # 只有 safetensors -> 自动转换
        if auto_convert:
            sts = [f for f in os.listdir(d) if f.endswith(".safetensors")]
            if sts and os.path.exists(os.path.join(d, "config.json")):
                print(f"[acorn] 检测到 safetensors 权重, 正在转换 {d} ...")
                out = _auto_convert(d)
                if out and os.path.exists(tok):
                    return out, tok, None
        # 模型【库】目录: 每个模型一个子目录(models/Qwen3-8B/model.acorn …)
        # 之前只看一层 -> `acorn serve --model-dir models` 直接起不来
        # 多个子目录时按【最近修改】优先(用户刚 pull / 刚训的最可能是想要的)
        cands = []
        try:
            subs = [x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))]
        except OSError:
            subs = []
        for sub in subs:
            sd = os.path.join(d, sub)
            try:
                names = sorted(f for f in os.listdir(sd)
                               if f.endswith(".acorn"))
            except OSError:
                continue
            stok = os.path.join(sd, "tokenizer.json")
            if names and os.path.exists(stok):
                try:
                    mt = max(os.path.getmtime(os.path.join(sd, n))
                              for n in names)
                except OSError:
                    mt = 0
                cands.append((mt, os.path.join(sd, names[0]), stok))
        if cands:
            cands.sort(reverse=True)
            return cands[0][1], cands[0][2], None
    raise SystemExit(_no_model_guide(dirs))


def _auto_convert(model_dir):
    """读取 HF config.json 自动转换（单文件或分片）。"""
    import json
    from .llama import config_from_hf_json
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        c = json.load(f)
    cfg = config_from_hf_json(c, _peek_tensor_names(model_dir))
    out = os.path.join(model_dir, "model.acorn")
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        from .shard import convert_sharded
        convert_sharded(model_dir, out, cfg)
    else:
        from .llama import convert_safetensors
        src = os.path.join(model_dir, "model.safetensors")
        convert_safetensors(src, out, cfg, verbose=False)
    return out


def _peek_tensor_names(model_dir):
    """快速列出张量名（读 index 或单文件 header）。"""
    names = set()
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    try:
        if os.path.exists(idx):
            import json
            with open(idx, "r", encoding="utf-8") as f:
                names = set(json.load(f)["weight_map"].keys())
        else:
            from .safetensors import list_tensors
            names = set(list_tensors(
                os.path.join(model_dir, "model.safetensors")).keys())
    except Exception:
        pass
    return names


def _find_model_dir_placeholder():
    pass


def _has_pending_input():
    """判断 stdin 里是否还有已缓冲的输入（用于检测"粘贴了多行"）。"""
    try:
        if os.name == "nt":
            import msvcrt
            return bool(msvcrt.kbhit())
        import select
        return bool(select.select([sys.stdin], [], [], 0)[0])
    except Exception:
        return False


def _read_input(prompt):
    """读一行用户输入，支持多行：

    - 粘贴的多行文本 -> 一次性读入（按行拼接）
    - 行尾反斜杠 ``\\`` -> 续行模式（下一行继续）
    """
    line = input(prompt)
    if line.endswith("\\"):          # 显式续行
        parts = [line[:-1]]
        while True:
            more = input("  ... ")
            parts.append(more)
            if not more.endswith("\\"):
                break
        return "\n".join(parts)
    if _has_pending_input():         # 粘贴的多行
        parts = [line]
        while _has_pending_input():
            nxt = sys.stdin.readline()
            if not nxt:
                break
            parts.append(nxt.rstrip("\n"))
        return "\n".join(parts)
    return line


def main(argv=None) -> int:
    import argparse

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(prog="acorn chat",
                                 description="Acorn 本地 AI 聊天（TUI）")
    ap.add_argument("--model-dir", default=None,
                    help="模型目录（含 .acorn + tokenizer.json）")
    ap.add_argument("--auto-convert", action="store_true",
                    help="若目录只有 safetensors, 自动转换后使用")
    ap.add_argument("--eco", default="whisper",
                    choices=["whisper", "balanced", "turbo"],
                    help="能效档位（默认静音）")
    ap.add_argument("--system", default=None, help="系统提示词")
    ap.add_argument("--gpu", action="store_true", help="使用 CUDA 后端")
    ap.add_argument("--raw", action="store_true", help="原始输出（无渲染）")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="单轮回答的 token 上限（默认 4096; 会话内可用 /len N 调整）")
    ap.add_argument("--ctx", type=int, default=4096, help="上下文长度")
    ap.add_argument("--image", default=None,
                    help="随第一轮一起送入的图像(PNG 零依赖; 需模型带 .mm 旁挂)")
    ap.add_argument("--no-color", action="store_true",
                    help="关闭 ANSI 颜色(终端不渲染 ANSI 时用)")
    args = ap.parse_args(argv)

    import acorn
    from .session import ChatSession
    from .tui import (ThinkStream, LiveMarkdownStream, BOLD, GREEN, DIM, CYAN,
                      RESET, _COLOR)

    if args.no_color:
        # 运行期关闭颜色: 把 tui 的颜色常量清空
        import acorn.tui as _tui
        for _k in ("DIM", "BOLD", "ITALIC", "UNDERLINE", "CYAN", "GREEN",
                   "YELLOW", "MAGENTA", "BLUE", "RESET"):
            setattr(_tui, _k, "")
        _COLOR = False

    acorn_path, tok_path, _ = _find_model(args.model_dir, args.auto_convert)
    name = os.path.basename(os.path.dirname(acorn_path))

    dev_note = "CPU"
    if args.gpu:
        try:
            import torch
            if torch.cuda.is_available():
                dev_note = f"GPU: {torch.cuda.get_device_name(0)}"
        except Exception:
            pass

    print("=" * 60)
    print(f"  {BOLD}Acorn 本地聊天室{RESET} | {name} | eco={args.eco} | {dev_note}"
          f" | 颜色:{'开' if _COLOR else '关(无 ANSI 残片)'}")
    print(f"  {DIM}/exit 退出 · /new 新对话 · /eco 切档 · /spec 投机 · /think 思考显隐 · /len 回答上限 · /raw 渲染{RESET}")
    print(f"  {DIM}多行输入: 直接粘贴多行, 或行尾加 \\\\ 续行{RESET}")
    print("=" * 60)

    m = acorn.load(acorn_path, tokenizer_path=tok_path, kv_cache_kind="int8",
                   ctx=args.ctx, eco=args.eco, device="cuda" if args.gpu else None)
    sess = ChatSession(m, system=args.system, ctx_limit=args.ctx)
    spec = False
    raw = args.raw
    show_think = True
    max_tokens = args.max_tokens
    if args.image:
        try:
            sess.add_image(args.image)
            print(f"  {DIM}[已加入图像: {args.image}]{RESET}")
        except Exception as e:
            print(f"  {DIM}[图像不可用: {e}]{RESET}")

    while True:
        try:
            user = _read_input(f"\n{GREEN}你{RESET}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/new":
            sess = ChatSession(m, system=args.system, ctx_limit=args.ctx)
            print(f"  {DIM}[新对话已开启]{RESET}")
            continue
        if user.startswith("/eco"):
            parts = user.split()
            lv = parts[1] if len(parts) > 1 else "whisper"
            m.set_eco(lv)
            print(f"  {DIM}[eco -> {lv}]{RESET}")
            continue
        if user == "/spec":
            spec = not spec
            print(f"  {DIM}[投机解码 {'开' if spec else '关'}]{RESET}")
            continue
        if user == "/raw":
            raw = not raw
            print(f"  {DIM}[Markdown 渲染 {'关' if raw else '开'}]{RESET}")
            continue
        if user == "/think":
            show_think = not show_think
            print(f"  {DIM}[思考显示 {'关(只留 think done) ' if not show_think else '开'}]{RESET}")
            continue
        if user.startswith("/image"):
            parts = user.split(None, 1)
            if len(parts) > 1:
                try:
                    sess.add_image(parts[1].strip())
                    print(f"  {DIM}[已加入图像: {parts[1].strip()}(下一轮生效)]{RESET}")
                except Exception as e:
                    print(f"  {DIM}[图像不可用: {e}]{RESET}")
            else:
                print(f"  {DIM}[用法: /image path/to.png]{RESET}")
            continue
        if user.startswith("/len"):
            parts = user.split()
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) > 0:
                max_tokens = int(parts[1])
                print(f"  {DIM}[回答上限 -> {max_tokens} tokens]{RESET}")
            else:
                print(f"  {DIM}[当前上限 {max_tokens} tokens · 用法: /len 800]{RESET}")
            continue
        if user == "/info":
            i = m.eco.info() if m.eco else {}
            print(f"  {DIM}eco={i.get('level')} threads={i.get('threads')} | "
                  f"轮次={getattr(sess, 'turns', 0)} | "
                  f"上下文={len(getattr(sess, 'ids', []))} tok{RESET}")
            continue

        print(f"{CYAN}AI{RESET}> ", end="", flush=True)
        think = ThinkStream(echo=not raw,
                            initial="thinking" if getattr(sess, "thinking", False)
                            else "pre",
                            blank_fallback=not getattr(sess, "has_close_tag", False),
                            show_think=show_think)
        md = LiveMarkdownStream()
        try:
            gen = sess.send(user, max_tokens=max_tokens, temperature=0.7,
                            top_k=40, top_p=0.9, repetition=1.1,
                            stream=True, speculative=spec)
            try:
                for chunk in gen:
                    if raw:
                        print(chunk, end="", flush=True)
                        continue
                    vis = think.feed(chunk)
                    if think.mode == "thinking":
                        print(vis, end="", flush=True)
                    else:
                        md.feed(vis)
            finally:
                # 显式关闭生成器: 触发 send() 内的 finally -> 会话回滚
                # (异常 traceback 会持有生成器引用, 不主动 close 则回滚延迟到 GC)
                gen.close()
            if not raw:
                think.finish()
                md.flush()
        except KeyboardInterrupt:
            # 生成器已关闭并回滚(上下文完好), 会话可继续
            if not raw:
                think.finish()
                md.flush()
            print(f"\n  {DIM}[已中断 · 上下文未受损, 可继续提问]{RESET}")
        except Exception as e:
            print(f"\n  {DIM}[错误: {e}]{RESET}")
        print()
        st = getattr(sess, "last_stats", None)
        if st:
            if st.get("stopped_by") == "length":
                print(f"  {DIM}⏹ 已达回答上限 {max_tokens} tokens 被截断"
                      f"（/len {min(max_tokens * 2, 4096)} 可调大后重问）{RESET}")
            print(f"  {DIM}[{st['tokens']} tok · {st['tok_per_s']:.1f} tok/s]{RESET}")
    return 0
