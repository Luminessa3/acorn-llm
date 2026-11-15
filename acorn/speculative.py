"""
acorn.speculative — 投机解码（Prompt-Lookup, 修正版）
========================================================
串行墙的破法: 一次前向验证 K 个草稿 token, 接受率 λ>1 时有效吞吐 ↑λ 倍。

正确性要点（上一版的 bug 教训）:
  草稿 d[0] 必须用【上一前向的 last_logits】验证——它发生在本次前向之前;
  d[1..K-1] 用本次前向的 rows[0..K-2] 验证;
  rows[K-1] 产出下一个真 token 并成为新的 last_logits。
  任何一步失配即停止接受, cache 回退到已提交长度（后续覆盖写）。
"""
from __future__ import annotations

import numpy as _np


def find_draft(all_ids, max_draft: int = 4, min_ngram: int = 2,
               search_window: int = 512):
    """n-gram 后缀匹配草稿（从长到短, 更长的匹配更可靠）。

    search_window: 只在最近 N 个 token 中搜索（Python 扫描是 O(N·size)，
    全历史扫描会吃掉投机带来的全部收益）。
    """
    n = len(all_ids)
    if n < min_ngram + 1:
        return []
    lo = max(0, n - search_window)
    for size in range(min(10, n - 1), min_ngram - 1, -1):
        target = tuple(all_ids[n - size:])
        hist = all_ids[lo:n - 1]
        for i in range(len(hist) - size + 1):
            if tuple(hist[i:i + size]) == target:
                draft = []
                j = lo + i + size
                while j < len(all_ids) and len(draft) < max_draft:
                    draft.append(all_ids[j])
                    j += 1
                if draft:
                    return draft
    return []


def speculative_step(model, cache, last_logits, max_draft=4):
    """一步投机解码（贪心目标）。

    输入:
      cache        已包含 ...到已提交 token 的 KV
      last_logits  上一次前向的最后一行 logits（用于验证 draft[0]）
    返回:
      (accepted_ids, cache, new_last_logits, n_forward_positions)
      accepted_ids: 本步新提交的 token（≥1）
    """
    n_ctx_ids = cache.get("hist", [])          # 完整已提交序列（草稿用）
    draft = find_draft(n_ctx_ids, max_draft=max_draft)

    # ---- 验证 draft[0]（用 last_logits, 零成本） ----
    if not draft:
        nid = int(_np.argmax(last_logits))
        lg, cache = model.forward_single(nid, cache)
        return [nid], cache, lg, 1
    if int(_np.argmax(last_logits)) != draft[0]:
        # 首个草稿即失配: 走常规单步（用 last_logits 的 argmax）
        nid = int(_np.argmax(last_logits))
        lg, cache = model.forward_single(nid, cache)
        return [nid], cache, lg, 1

    # ---- draft[0] 命中: 批量前向验证 draft[1..] ----
    K = len(draft)
    rows = model.forward_batch(draft, cache)       # rows[k] = 看到 draft[0..k] 后
    accepted = [draft[0]]
    new_last = None
    for k in range(K - 1):
        pred = int(_np.argmax(rows[k]))
        if pred == draft[k + 1]:
            accepted.append(draft[k + 1])
        else:
            # 失配: rows[k] 即为新 last_logits, 接受到此为止
            new_last = rows[k]
            break
    if new_last is None:
        new_last = rows[K - 1]                     # 全部接受, 下一 token 来自末行
    # cache 回退: 本次前向写入了 K 个位置, 提交了 len(accepted) 个
    cache["len"] -= (K - len(accepted))
    return accepted, cache, new_last, K
