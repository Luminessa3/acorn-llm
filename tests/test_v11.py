"""
test_v11.py — chat 层与投机解码自测
====================================
  1. 模板家族识别 + ChatML 构造
  2. 重复惩罚: 高惩罚下不再复读
  3. 停止序列: 命中即停且截除干净
  4. 投机解码金标准: 贪心投机 == 贪心常规（逐 token 一致）
  5. 真实模型端到端（有模型时）: chat 质量 + 投机加速
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import acorn  # noqa: E402
from acorn import chat as ch  # noqa: E402

import numpy as np  # noqa: E402

PASS = 0


def ok(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  [ok] {name} {detail}")


def test_templates():
    fam = ch.detect_family(["<|im_start|>", "<|im_end|>"])
    assert fam == "chatml"
    fam3 = ch.detect_family(["<|start_header_id|>"])
    assert fam3 == "llama3"
    assert ch.detect_family(["foo"]) == "raw"
    t = ch.apply_template("hi", "chatml")
    assert t.startswith("<|im_start|>user") and t.endswith("assistant\n")
    t2 = ch.apply_template("hi", "chatml", system="You are helpful.")
    assert "<|im_start|>system" in t2
    ok("模板识别与构造", True, "(chatml/llama3/raw + system)")


def test_render_messages():
    """按家族渲染多轮对话(服务端用; Llama3/Llama2 不能套 ChatML)。"""
    im_s = "<" + "|im_start|>"
    im_e = "<" + "|im_end|>"
    hdr = "<" + "|start_header_id|>"
    eot = "<" + "|eot_id|>"
    msgs = [{"role": "system", "content": "S"},
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "U2"}]
    ml = ch.render_messages(msgs, family="chatml")
    assert ml.count(im_s) == 5, ml
    assert ml.count(im_e) == 4, ml
    assert ml.endswith(im_s + "assistant\n"), ml
    assert "system\nS" in ml
    l3 = ch.render_messages(msgs, family="llama3")
    assert l3.count(hdr) == 5, l3
    assert l3.count(eot) == 4, l3
    assert l3.endswith(hdr + "assistant" + "<" + "|end_header_id|>" + "\n\n"), l3
    l2 = ch.render_messages(msgs, family="llama2")
    assert "[INST]" in l2 and "[/INST]" in l2, l2
    raw = ch.render_messages(msgs, family="raw")
    assert raw.endswith("assistant\n"), raw
    ok("按家族渲染多轮对话", True,
       "(chatml/llama3/llama2/raw 四种格式)")


def test_penalties():
    lg = np.array([5.0, 4.0, 3.0, 1.0])
    out = ch.apply_penalties(lg.copy(), [0, 1], repetition=2.0)
    # 已出现 token 被压（正 logit 除以 2）
    assert out[0] < 5.0 and out[1] < 4.0 and out[2] == 3.0
    # 强惩罚下 argmax 翻转（不再复读 token0）
    assert int(np.argmax(out)) != 0
    ok("重复惩罚", True, "(已出现 token 被压, argmax 翻转)")


def test_stopper():
    class FakeTok:
        def decode(self, ids):
            return "x" * sum(ids)

    sp = ch.Stopper([[99, 98]], tokenizer=FakeTok(), stop_strings=())
    assert not sp.check(1)
    assert not sp.check(99)
    assert sp.check(98)                      # 命中 [99, 98]
    assert sp.trim([1, 2, 99, 98]) == [1, 2]  # 截除
    ok("停止序列", True, "(多序列检测 + 截除)")


def test_speculative_golden():
    """金标准: 贪心投机 == 贪心常规（真实 Qwen 或跳过）。"""
    MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "models", "Qwen2.5-0.5B")
    if not os.path.exists(os.path.join(MODEL_DIR, "qwen.acorn")):
        print("  [skip] 无 Qwen 模型")
        return
    m = acorn.load(os.path.join(MODEL_DIR, "qwen.acorn"),
                   tokenizer_path=os.path.join(MODEL_DIR, "tokenizer.json"),
                   kv_cache_kind="int8", ctx=2048)
    prompt = ("Q: What is 2+2?\nA: 4\nQ: What is 3+3?\nA: 6\n"
              "Q: What is 4+4?\nA:")
    t1, s1 = m.generate_chat(prompt, max_tokens=40, temperature=0.0,
                             repetition=1.0, speculative=False, seed=1)
    t2, s2 = m.generate_chat(prompt, max_tokens=40, temperature=0.0,
                             repetition=1.0, speculative=True, max_draft=4,
                             seed=1)
    assert t1 == t2, f"投机与常规不一致!\n常规: {t1!r}\n投机: {t2!r}"
    ok("投机解码金标准", True,
       f"(输出逐字一致, 投机 {s2['tok_per_s']:.1f} vs 常规 {s1['tok_per_s']:.1f} tok/s, "
       f"接受率 {s2['accept_rate']:.2f})")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"acorn {acorn.__version__} v0.11 chat/投机自测")
    test_templates()
    test_render_messages()
    test_penalties()
    test_stopper()
    test_speculative_golden()
    print(f"\n全部通过 ({PASS} 项)")
