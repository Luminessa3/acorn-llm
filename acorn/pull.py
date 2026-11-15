"""
acorn.pull — 一键下载模型并转成 .acorn（"装完即用"的关键一步）
=============================================================
目标: 用户不需要知道模型格式、参数、分片、转换命令, 只需要:

    acorn pull Qwen2.5-0.5B-Instruct

就能得到一个能直接 `acorn chat` / `acorn serve` 的本地模型。

下载源: ModelScope (国内直连, 免梯)。已存在且大小一致的文件会跳过(断点续传)。
转换: 复用既有 safetensors -> .acorn 通路(单文件/分片都支持)。
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

__all__ = ["pull", "list_models", "PRESETS"]

# 精选预设: 只放"我们真实验过能跑"的模型(别吹)
PRESETS = {
    "Qwen2.5-0.5B-Instruct": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "size": "1.0 GB", "mem": "2 GB", "note": "最快上手, 纯 CPU 也能聊",
    },
    "Qwen2.5-1.5B-Instruct": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "size": "3.1 GB", "mem": "4 GB", "note": "更聪明, 8GB 内存机器可用",
    },
    "Qwen3-1.7B": {
        "repo": "Qwen/Qwen3-1.7B",
        "size": "3.4 GB", "mem": "5 GB", "note": "Qwen3, 支持思维链",
    },
    "Qwen3-4B": {
        "repo": "Qwen/Qwen3-4B",
        "size": "8 GB", "mem": "10 GB", "note": "质量明显好于 1.7B",
    },
    "Qwen3-8B": {
        "repo": "Qwen/Qwen3-8B",
        "size": "16 GB", "mem": "12 GB", "note": "本机实测 3.2 tok/s(g=256)",
    },
    "Llama-3.2-1B-Instruct": {
        "repo": "LLM-Research/Llama-3.2-1B-Instruct",
        "size": "2.5 GB", "mem": "3 GB", "note": "Meta Llama 架构, 测试 Llama3 模板",
    },
    "Gemma-2-2B-it": {
        "repo": "google/gemma-2-2b-it",
        "size": "5.2 GB", "mem": "6 GB", "note": "Google Gemma-2 架构(GeGLU+滑窗)",
    },
}

_MS = "https://modelscope.cn/api/v1/models"


def _ua():
    return {"User-Agent": "Mozilla/5.0 (acorn-pull)"}


def list_models():
    """返回预设列表（给 CLI 打印）。"""
    return [{"name": k, **v} for k, v in PRESETS.items()]


def _repo_files(repo):
    """列出仓库文件(name, size)。"""
    url = f"{_MS}/{repo}/repo/files?Revision=master&Root="
    req = urllib.request.Request(url, headers=_ua())
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode("utf-8"))
    return [{"name": f.get("Name"), "size": int(f.get("Size") or 0)}
            for f in d.get("Data", {}).get("Files", [])]


def _need(files):
    """挑出转换需要的文件: 配置 + tokenizer + 权重(单文件或分片)。"""
    names = {f["name"] for f in files}
    want = []
    for n in ("config.json", "tokenizer.json", "tokenizer_config.json",
              "generation_config.json", "vocab.json", "merges.txt",
              "model.safetensors.index.json"):
        if n in names:
            want.append(n)
    for n in sorted(names):
        if n.startswith("model-") and n.endswith(".safetensors"):
            want.append(n)
    if "model.safetensors" in names:
        want.append("model.safetensors")
    return want


def _download(repo, fname, dst, timeout=600, retries=3):
    """下载单文件(流式 + 进度 + 断线重试 + 断点续传); 已完整存在则跳过。"""
    url = f"{_MS}/{repo}/repo?FilePath={fname}"
    expected = 0
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        try:
            files = _repo_files(repo)
            expected = next((f["size"] for f in files if f["name"] == fname), 0)
            local = os.path.getsize(dst)
            if expected > 0 and local >= expected:
                return local, True
            if expected > 0 and local < expected:
                print(f"    {fname}: 不完整({local/1e6:.0f}/{expected/1e6:.0f}MB), 重下",
                      flush=True)
        except Exception:
            pass
    tmp = dst + ".part"
    for attempt in range(retries):
        try:
            resume = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            headers = dict(_ua())
            if resume > 0:
                headers["Range"] = f"bytes={resume}-"
                print(f"    {fname}: 断点续传(从 {resume/1e6:.0f}MB)", flush=True)
            req = urllib.request.Request(url, headers=headers)
            t0 = time.time()
            last = 0
            with urllib.request.urlopen(req, timeout=timeout) as r:
                cl = int(r.headers.get("Content-Length") or 0)
                total = max(expected, cl + resume if resume else cl)
                got = resume
                mode = "ab" if resume > 0 else "wb"
                with open(tmp, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 2:
                            last = time.time()
                            pct = (got / total * 100) if total else 0
                            print(f"    {fname}: {got/1e6:8.1f} MB"
                                  f"{f'  {pct:5.1f}%' if total else ''}"
                                  f"  {got/max(time.time()-t0+resume,1e-9)/1e6:.0f} MB/s",
                                  flush=True)
            actual = os.path.getsize(tmp)
            if total > 0 and actual < total:
                print(f"    {fname}: 不完整({actual/1e6:.0f}/{total/1e6:.0f}MB), "
                      f"重试 {attempt+1}/{retries}", flush=True)
                continue
            os.replace(tmp, dst)
            return os.path.getsize(dst), False
        except Exception as e:
            print(f"    {fname}: {type(e).__name__}, 重试 {attempt+1}/{retries}",
                  flush=True)
            time.sleep(2)
    raise SystemExit(f"[pull] {fname} 下载失败({retries} 次重试后仍不完整), 请重跑")

def pull(name, dest_dir="models", convert=True, repo=None, quiet=False):
    """下载指定模型并(可选)转换成 .acorn。

    返回 .acorn 路径(转换成功时)或模型目录。
    """
    preset = PRESETS.get(name)
    if preset is None and repo is None:
        raise SystemExit(
            f"未知模型: {name}\n"
            f"可用: {', '.join(PRESETS)}\n"
            f"(也支持 --repo 组织/仓库 直接指定任意 ModelScope 模型)")
    if preset:
        repo = preset["repo"]
    target = os.path.join(dest_dir, name)
    os.makedirs(target, exist_ok=True)

    if not quiet:
        print(f"[pull] {name}  ({repo})")
    files = _repo_files(repo)
    want = _need(files)
    if not any(f.endswith(".safetensors") for f in want):
        raise SystemExit(f"[pull] 仓库里没找到权重文件: {repo}")

    for fname in want:
        dst = os.path.join(target, fname)
        size, cached = _download(repo, fname, dst)
        if not quiet:
            tag = "(已缓存)" if cached else ""
            print(f"    {fname}  {size/1e6:.1f} MB {tag}", flush=True)

    if not convert:
        return target

    if not quiet:
        print("[pull] 转换成 .acorn(int4)…", flush=True)
    from .chat_cli import _auto_convert
    out = _auto_convert(target)
    if out and os.path.exists(out):
        final = os.path.join(target, os.path.basename(out))
        if os.path.abspath(final) != os.path.abspath(out):
            if os.path.exists(final):
                os.remove(final)
            os.replace(out, final)
            out = final
        if not quiet:
            print(f"[pull] 完成: {out}  "
                  f"({os.path.getsize(out)/1e6:.0f} MB)")
            print(f"[pull] 现在就能用:  acorn chat --model-dir {target}")
        return out
    raise SystemExit("[pull] 转换失败(检查 config.json 是否存在)")