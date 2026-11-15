"""
test_v34.py — 「训完立刻能聊」闭环回归（Web UI 一键聊刚训的模型）
================================================================
目标(M4): 命令行训练完 -> 浏览器里就能和刚训的模型对话, 不重启服务。

覆盖:
  1. `_scan_library`: 同目录多模型时名字要能区分(否则训练产物与基座同名),
     并标记 is_tuned(文件名带 tuned/finetune/lora)
  2. `_find_model`: 模型【库】目录(每个模型一个子目录)也能找到模型
     (之前只看一层 -> `acorn serve --model-dir models` 直接起不来)
  3. `acorn lora` 默认把产物写在基座同目录(那里就有 tokenizer.json,
     且正是 Web UI 扫的目录)
  4. Web UI: 有刷新按钮 + 自动发现新模型(watchLib) + 微调标记样式
  5. 真浏览器: 模型库列出训练产物(带"微调"标记) -> 点"载入" -> 热切换
     成功 -> 发消息 -> 助手回复真的出现在 DOM 里
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import acorn  # noqa: E402
from acorn.webui import UI_HTML  # noqa: E402
from acorn.server import _scan_library, _model_display_name  # noqa: E402
from acorn.chat_cli import _find_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
BASE_DIR = os.path.join(MODELS, "Qwen2.5-0.5B-Instruct")
BASE = os.path.join(BASE_DIR, "model.acorn")

PASS = 0
SKIP = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def skip(name, why):
    global SKIP
    SKIP += 1
    print(f"  [skip] {name} ({why})")


def test_scan_library_naming():
    """同目录多模型 -> 名字要能区分; 训练产物要打标记。"""
    tmp = tempfile.mkdtemp()
    try:
        sub = os.path.join(tmp, "MyModel")
        os.makedirs(sub)
        a = os.path.join(sub, "model.acorn")
        b = os.path.join(sub, "model-tuned.acorn")
        for p in (a, b):
            with open(p, "wb") as f:
                f.write(b"x" * 1024)
        items = _scan_library(tmp)
        mine = {os.path.basename(i["file"]): i for i in items
                if "MyModel" in i["path"]}
        ok("扫描到两个模型", len(mine) == 2, f"{len(mine)} 个")
        ok("训练产物打上 is_tuned 标记",
           mine["model-tuned.acorn"]["is_tuned"] is True)
        ok("基座不打标记", mine["model.acorn"]["is_tuned"] is False)
        ok("同目录多模型 -> 名字带文件名",
           "model-tuned" in mine["model-tuned.acorn"]["name"],
           f"-> {mine['model-tuned.acorn']['name']}")
        ok("两个模型名字不同",
           mine["model.acorn"]["name"] != mine["model-tuned.acorn"]["name"],
           f"{mine['model.acorn']['name']} vs {mine['model-tuned.acorn']['name']}")
        # 单模型目录 -> 名字就是目录名(好认)
        solo = os.path.join(tmp, "Solo")
        os.makedirs(solo)
        with open(os.path.join(solo, "model.acorn"), "wb") as f:
            f.write(b"x")
        one = [i for i in _scan_library(tmp) if i["file"] == "model.acorn"
               and "Solo" in i["path"]][0]
        ok("单模型目录名即展示名", one["name"] == "Solo", f"-> {one['name']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_find_model_in_library_dir():
    """模型库目录(每个模型一个子目录)也要能找到模型。"""
    if not os.path.exists(BASE):
        skip("_find_model 找模型库目录", "无本地模型")
        return
    try:
        ap, tk, _ = _find_model(MODELS, False)
    except SystemExit as e:
        raise AssertionError(f"_find_model 在模型库目录失败: {e}")
    ok("_find_model 能在模型库目录找到", os.path.exists(ap), f"-> {ap}")
    ok("同时找到 tokenizer", tk and os.path.exists(tk), f"-> {tk}")


def test_lora_default_output():
    """acorn lora 默认输出到基座同目录(带 -tuned 后缀)。"""
    src = open(os.path.join(ROOT, "acorn", "__main__.py"),
               encoding="utf-8").read()
    ok("默认输出用基座同目录", "base_dir = os.path.dirname(os.path.abspath(args.model))"
       in src)
    ok("默认文件名带 -tuned", 'f"{base_name}-tuned.acorn"' in src)
    ok("提示如何在浏览器里聊", "本地模型库" in src and "载入" in src)


def test_webui_features():
    """Web UI 必须有刷新按钮 + 自动发现 + 微调标记。"""
    ok("有模型库刷新按钮", 'id="librefresh"' in UI_HTML)
    ok("有自动发现新模型", "watchLib" in UI_HTML and "setInterval(watchLib" in UI_HTML)
    ok("模型条目渲染微调标记", "is_tuned" in UI_HTML and "class=\"tag\"" in UI_HTML)
    ok("模型库渲染抽成函数", "async function renderLib()" in UI_HTML)
    ok("有 .tag 样式", ".lib .tag{" in UI_HTML)
    node = shutil.which("node")
    if not node:
        skip("JS 语法检查", "无 node")
        return
    scripts = re.findall(r"<script>(.*?)</script>", UI_HTML, re.S)
    tmp = tempfile.mkdtemp()
    try:
        for i, s in enumerate(scripts):
            f = os.path.join(tmp, f"s{i}.js")
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(s)
            r = subprocess.run([node, "--check", f], capture_output=True,
                               text=True, timeout=60)
            ok(f"JS 语法(块{i})", r.returncode == 0, r.stderr.strip()[:120])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_browser_load_tuned():
    """真浏览器: 训练产物出现在模型库 -> 点载入 -> 热切换 -> 能对话。"""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        skip("浏览器端到端", "无 playwright")
        return
    if not os.path.exists(BASE):
        skip("浏览器端到端", "无本地模型")
        return
    # 造一个"训练产物"(复制基座) —— 不真训练, 测的是发现/载入/对话链路
    tuned = os.path.join(BASE_DIR, "model-tuned.acorn")
    made = False
    if not os.path.exists(tuned):
        shutil.copyfile(BASE, tuned)
        made = True
    port = 11744
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "acorn", "serve", "--model-dir", MODELS,
         "--port", str(port), "--ctx", "512"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")
    try:
        base = f"http://127.0.0.1:{port}/"
        deadline = time.time() + 240
        up = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                import urllib.request
                urllib.request.urlopen(base, timeout=5).read(64)
                up = True
                break
            except Exception:
                time.sleep(1.5)
        assert up, f"服务未就绪 (rc={proc.poll()})"

        errors = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            ctx = browser.new_context(viewport={"width": 1280, "height": 860})
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)[:300]))
            page.goto(base, wait_until="networkidle", timeout=60000)
            page.wait_for_timeout(1500)

            ok("页面无 JS 异常", not errors, str(errors[:2]))
            # 模型库里要有训练产物
            n = page.eval_on_selector_all("#lib .lib", "e => e.length")
            ok("模型库列出多个模型", n >= 2, f"{n} 个")
            has_tuned = page.eval_on_selector_all(
                "#lib .lib .tag", "e => e.length")
            ok("训练产物带'微调'标记", has_tuned >= 1, f"{has_tuned} 个")
            # 刷新按钮可用
            page.click("#librefresh")
            page.wait_for_timeout(800)
            ok("刷新按钮不报错", not errors, str(errors[:2]))
            # 点"载入"训练产物 -> 热切换
            idx = page.evaluate(
                "() => [...document.querySelectorAll('#lib .lib')]"
                ".findIndex(e => e.querySelector('.tag'))")
            ok("找到带微调标记的条目", idx >= 0, f"index={idx}")
            page.eval_on_selector_all(
                "#lib .lib",
                "(els, i) => els[i].querySelector('[data-load]').click()", idx)
            page.wait_for_timeout(1500)
            # 等待载入完成(状态栏出现"已切换"或顶栏模型名变化)
            ok("热切换无 JS 异常", not errors, str(errors[:2]))
            # 发消息, 确认助手回复进 DOM
            page.fill("#in", "你好")
            page.keyboard.press("Control+Enter")
            page.wait_for_timeout(200)
            deadline = time.time() + 180
            got = False
            while time.time() < deadline:
                # 助手气泡(.msg.bot)出现且有实际文本 -> 回复真的渲染了
                n_bot = page.eval_on_selector_all("#msgs .msg.bot", "e => e.length")
                if n_bot >= 1:
                    body = page.eval_on_selector(
                        "#msgs .msg.bot .body", "e => (e.innerText||'').trim()")
                    if body:
                        got = True
                        break
                page.wait_for_timeout(1000)
            ok("助手回复出现在 DOM 里", got,
               (page.eval_on_selector("#msgs .msg.bot .body",
                                      "e => (e.innerText||'').slice(0,60)")
                if page.eval_on_selector_all("#msgs .msg.bot", "e => e.length")
                else "没有 .msg.bot"))
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        if made and os.path.exists(tuned):
            os.remove(tuned)


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.34 「训完立刻能聊」回归")
    test_scan_library_naming()
    test_find_model_in_library_dir()
    test_lora_default_output()
    test_webui_features()
    test_browser_load_tuned()
    print(f"\n全部通过 ({PASS} 项, 跳过 {SKIP} 项)")
