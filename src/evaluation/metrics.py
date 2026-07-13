from __future__ import annotations

import re
from collections import Counter


def token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def rouge_l(prediction: str, reference: str) -> float:
    pred_tokens = token_set(prediction)
    ref_tokens = token_set(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = pred_tokens & ref_tokens
    precision = len(overlap) / len(pred_tokens)
    recall = len(overlap) / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def topic_f1(pred_topics: list[str], ref_topics: list[str]) -> dict[str, float]:
    pred = {t.lower().strip() for t in pred_topics}
    ref = {t.lower().strip() for t in ref_topics}
    if not pred and not ref:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred or not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    overlap = pred & ref
    precision = len(overlap) / len(pred)
    recall = len(overlap) / len(ref)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    if not expected_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = sum(1 for eid in expected_ids if eid in top_k)
    return hits / len(expected_ids)


def mrr_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    expected = set(expected_ids)
    for rank, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in expected:
            return 1.0 / rank
    return 0.0
