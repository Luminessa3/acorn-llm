"""
test_v37.py — A5「失败可见 + 可诊断」回归
========================================
验收(PRODUCT_PLAN A5): 断网、模型损坏、(内存不足)、端口占用 4 种故障,
每条都有"中文原因 + 一条建议"; 兜底输出不裸奔; acorn doctor 可运行。

覆盖:
  1. explain(): 网络 / 模型损坏 / 文件截断 / 端口 / 内存 / 授权 / 磁盘 /
     文件不存在 / 签名无效 -> 每条都有中文建议
  2. report(): 已知异常输出建议; 未知异常写日志并指路(不裸 traceback)
  3. 文件级完整性: 截断模型 >5% 缺失必须报错(此前 repair 静默填零会
     造出"全零假模型"还照常启动); <5% 走告警(不破坏 D4)
  4. 加密包自检只对加密包生效(曾因放错位置把免费模型也挡了)
  5. doctor() 可运行且各项有结论
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

import acorn  # noqa: E402
import importlib
from acorn.diagnostics import explain, report  # noqa: E402

PK = importlib.import_module("acorn.pack")
INT = importlib.import_module("acorn.integrity")

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_explain_network():
    e = None
    try:
        raise ConnectionError("[WinError 10061] 由于目标计算机积极拒绝，无法连接。")
    except Exception as ex:
        e = ex
    hint = explain(e, "pull")
    ok("断网 -> 中文建议", hint and "网络连不上" in hint, hint[:40])


def test_explain_truncated_model():
    e = ValueError("模型文件不完整: 实际 0.0 MB, 按文件头应有 250.5 MB(缺 100%)"
                   "。通常是下载或拷贝被中断。建议: 重新下载该模型")
    hint = explain(e, "chat")
    ok("模型截断 -> 建议重下", hint and "不完整" in hint and "pull" in hint,
       hint[:40])


def test_explain_not_acorn():
    e = ValueError("不是 AcornPack 文件（magic 不符）")
    hint = explain(e, "chat")
    ok("非 .acorn 文件 -> 建议重下", hint and "不是有效的 .acorn" in hint)


def test_explain_port():
    e = PermissionError("[WinError 10013] 以一种访问权限不允许的方式做了一个"
                        "访问套接字的尝试。")
    hint = explain(e, "serve")
    ok("端口占用 -> 建议换端口", hint and "端口" in hint and "--port" in hint)


def test_explain_memory():
    e = MemoryError()
    hint = explain(e, "run")
    ok("内存不足 -> 建议小模型/瘦身", hint and "内存不足" in hint
       and ("shrink" in hint or "0.5B" in hint))


def test_explain_license():
    e = ValueError("这是加密模型包(需要有效授权才能加载)")
    hint = explain(e, "chat")
    ok("加密包无授权 -> 指路 license", hint and "license" in hint)
    e2 = ValueError("模型包解密失败: 完整性标签不匹配")
    hint2 = explain(e2, "chat")
    ok("解密失败 -> 说明机器绑定", hint2 and "解密失败" in hint2)


def test_explain_disk_and_missing():
    e = OSError("No space left on device")
    ok("磁盘满 -> 建议清理", "磁盘" in (explain(e) or ""))
    e2 = FileNotFoundError(2, "No such file", "models/x/tokenizer.json")
    h2 = explain(e2)
    ok("缺 tokenizer -> 指路", h2 and "tokenizer" in h2)


def test_report_known_vs_unknown():
    """已知异常给建议; 未知异常写日志并指路(不裸 traceback)。"""
    import io
    import contextlib
    old = sys.stderr
    try:
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rc = report(ValueError("模型文件不完整: 测试"), "chat")
        text = buf.getvalue()
        ok("已知异常: 输出建议", rc == 1 and "建议" in text and "doctor" in text)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rc = report(ZeroDivisionError("division by zero"), "chat")
        text = buf.getvalue()
        log = os.path.join(os.path.expanduser("~"), ".acorn", "last_error.log")
        ok("未知异常: 写日志 + 指路",
           rc == 1 and "last_error.log" in text and os.path.exists(log))
    finally:
        sys.stderr = old


def test_truncated_model_rejected():
    """截断 >5% 的模型必须报错(此前 repair 静默填零造出全零假模型)。"""
    from acorn.llama import LlamaConfig
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "t.acorn")
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1,
                      intermediate_size=64, max_position_embeddings=64,
                      tie_word_embeddings=True)
    specs = []
    rng = np.random.default_rng(0)
    for i in range(6):
        arr = (rng.standard_normal((32, 32)) * 0.2).astype("float32")
        packed, scales = PK.quantize_int4_blocks(arr, group=0)
        specs.append({"name": f"model.layers.0.m{i}.weight", "dtype": "int4",
                      "shape": [32, 32], "data": packed, "scales": scales,
                      "layout": "blocks"})
    PK.save_acorn(path, cfg.to_dict(), specs, [])
    full_size = os.path.getsize(path)
    # 截断掉 30%(>5%)
    with open(path, "rb") as f:
        data = f.read(int(full_size * 0.7))
    with open(path, "wb") as f:
        f.write(data)
    try:
        PK.load_acorn_full(path)      # repair 模式(默认)
        ok("截断 30% 的模型被拒绝(不再静默填零)", False)
    except ValueError as e:
        ok("截断 30% 的模型被拒绝", "不完整" in str(e), str(e)[:56])
    os.remove(path)


def test_integrity_only_for_encrypted():
    """免费模型绝不能被完整性自检挡住(曾因放错位置全部加载失败)。"""
    src = os.path.join(INT._pkg_dir(), "pack.py")
    text = open(src, encoding="utf-8").read()
    # require_integrity 必须出现在【加密分支内部】—— 用一个特征判断:
    # 它的前一行(或附近)应是加密分支的注释/判断
    idx = text.find('require_integrity("加密模型包")')
    ok("pack.py 有加密包自检", idx > 0)
    enc_idx = text.rfind('if header.get("encrypted")', 0, idx)
    ok("自检在加密分支之内", enc_idx > 0 and idx - enc_idx < 600,
       f"距离 {idx - enc_idx} 字符")
    # 免费路径上不应出现强制自检
    before_enc = text[:enc_idx]
    ok("免费路径无强制自检",
       'require_integrity("加密模型包")' not in before_enc)


def test_doctor_runs():
    """doctor 可运行, 每项有结论, 不抛异常。"""
    from acorn.diagnostics import doctor
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = doctor()
    text = buf.getvalue()
    ok("doctor 输出报告", "acorn doctor" in text and "Python" in text)
    ok("doctor 各项有 ✓/✗ 结论", text.count("[✓]") + text.count("[✗]") >= 6)
    ok("doctor 返回码合法", rc in (0, 1))


if __name__ == "__main__":
    print(f"acorn {acorn.__version__} v0.37 A5 失败可见+可诊断 回归")
    test_explain_network()
    test_explain_truncated_model()
    test_explain_not_acorn()
    test_explain_port()
    test_explain_memory()
    test_explain_license()
    test_explain_disk_and_missing()
    test_report_known_vs_unknown()
    test_truncated_model_rejected()
    test_integrity_only_for_encrypted()
    test_doctor_runs()
    print(f"\n全部通过 ({PASS} 项)")
