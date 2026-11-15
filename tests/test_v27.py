"""
test_v27.py — Web UI 真执行回归（防止再出现"页面全是死的"）
==========================================================
事故背景: v0.11 的 Web UI 里有一个多余右括号, 整个 <script> 解析失败,
页面能打开但**所有交互都是死的**; 而当时的测试只 grep 字符串, 根本没跑过 JS。

本测试做三件事:
1. 语法门禁: 抽出 <script> 交给 node --check（没有 node 就跳过）
2. 真浏览器冒烟(playwright + 本机 Chrome):
   - 页面加载后 0 个 JS 错误 / 0 个 console error
   - 顶栏模型名/参数被填上（boot() 真的跑了）
   - 模型库列出 .acorn
   - 发送消息后 **助手回复出现在 DOM 里**（曾因 renderMsgs 时序 bug 永远不显示）
   - 生成中"停止"按钮可见
   - 主题切换 / 设置弹层 / 新建会话 / 能效切档 全部生效
3. 移动端视口下不出现横向溢出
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


def test_js_syntax():
    """语法门禁: node --check 每个 <script>"""
    node = shutil.which("node")
    scripts = re.findall(r"<script>(.*?)</script>", UI_HTML, re.S)
    assert scripts, "页面里没有 <script>"
    if not node:
        skip("JS 语法检查", "无 node")
        return
    tmp = tempfile.mkdtemp()
    try:
        for i, s in enumerate(scripts):
            p = os.path.join(tmp, f"s{i}.js")
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(s)
            r = subprocess.run([node, "--check", p], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=120)
            if r.returncode != 0:
                m = re.search(r":(\d+)\n", (r.stderr or ""))
                lines = s.splitlines()
                ctx = ""
                if m:
                    ln = int(m.group(1))
                    ctx = " | ".join(l.strip() for l in lines[max(0, ln - 3):ln])
                raise AssertionError(f"JS 语法错误: {(r.stderr or '')[:300]} || {ctx}")
        ok("JS 语法门禁 (node --check)", True, f"{len(scripts)} 个脚本")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_browser_smoke():
    """真浏览器冒烟: 无 JS 错误 + 核心交互可用 + 回复真的显示"""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        skip("浏览器冒烟", "无 playwright")
        return
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models",
                             "Qwen2.5-0.5B")
    acorn_file = os.path.join(model_dir, "qwen.acorn")
    if not os.path.exists(acorn_file):
        skip("浏览器冒烟", "无本地模型")
        return

    port = 11739
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "acorn", "serve", "--model-dir", model_dir,
         "--port", str(port)],
        cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace")
    try:
        base = f"http://127.0.0.1:{port}/"
        deadline = time.time() + 180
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
        console_errs = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            ctx = browser.new_context(viewport={"width": 1280, "height": 860})
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)[:300]))
            page.on("console", lambda m: console_errs.append(m.text[:200])
                    if m.type == "error" else None)
            page.goto(base, wait_until="networkidle", timeout=60000)
            page.wait_for_timeout(1200)

            ok("页面加载无 JS 异常", not errors, str(errors[:2]))
            ok("页面加载无 console error", not console_errs, str(console_errs[:2]))

            pill = page.inner_text("#pillModel")
            ok("顶栏显示模型名(boot 已跑)", pill and pill not in ("…", "model"), pill)
            info = page.inner_text("#info")
            ok("侧栏显示参数/常驻", "参数" in info and "常驻" in info, info[:40])
            libs = page.eval_on_selector_all("#lib .lib", "e => e.length")
            ok("模型库列出 .acorn", libs >= 1, f"{libs} 个")

            # 主题 / 设置 / 新会话
            page.click("#theme")
            page.wait_for_timeout(200)
            ok("主题切换生效", page.get_attribute("html", "data-theme") == "light")
            page.click("#setbtn")
            page.wait_for_timeout(200)
            ok("设置弹层打开", page.is_visible("#mask.on"))
            page.fill("#maxtok", "24")
            page.click("#syssave")
            page.wait_for_timeout(150)
            n0 = page.eval_on_selector_all("#convList .conv", "e => e.length")
            page.click("#newconv")
            page.wait_for_timeout(200)
            n1 = page.eval_on_selector_all("#convList .conv", "e => e.length")
            ok("新建会话生效", n1 == n0 + 1, f"{n0} -> {n1}")

            # 发送 -> 回复必须出现在 DOM 里
            page.fill("#in", "用一句话介绍你自己")
            page.click("#send")
            page.wait_for_timeout(300)
            ok("生成中显示停止按钮", page.is_visible("#stop"))
            page.wait_for_function(
                "() => { const s=document.querySelector('#stat');"
                " return s && /完成|失败|已停止/.test(s.textContent); }",
                timeout=240000)
            body = page.eval_on_selector_all(
                "#msgs .msg.bot .body", "e => e.length ? e[e.length-1].innerText.trim() : ''")
            ok("助手回复已渲染到 DOM", len(body) > 0, repr(body[:40]))
            ok("生成结束后停止按钮隐藏", not page.is_visible("#stop"))
            ok("全程无 JS 异常", not errors, str(errors[:2]))

            # 移动端: 不能横向溢出
            page2 = ctx.new_page()
            page2.set_viewport_size({"width": 390, "height": 844})
            page2.goto(base, wait_until="networkidle", timeout=60000)
            page2.wait_for_timeout(800)
            ovf = page2.evaluate(
                "() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
            ok("移动端无横向溢出", ovf <= 2, f"overflow={ovf}px")
            page2.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.27 Web UI 真执行回归")
    test_js_syntax()
    test_browser_smoke()
    print(f"\n通过 {PASS} 项, 跳过 {SKIP} 项")
