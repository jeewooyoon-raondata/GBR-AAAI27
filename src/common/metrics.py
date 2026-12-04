"""Retrieval (Recall@k) and QA (EM/F1) metrics.

QA normalisation follows the SQuAD/MuSiQue ``normalize_answer`` (lowercase, strip
articles/punctuation/extra whitespace). List-valued gold answers (NQ ``reference``,
PopQA ``possible_answers``) are scored as the max over accepted answers.
"""
from __future__ import annotations

import re
import string
from collections import Counter


# ---------- retrieval ----------

def recall_at_k(retrieved_pids: list[int], gold_pids: set[int], k: int = 5) -> float:
    if not gold_pids:
        return 0.0
    topk = set(retrieved_pids[:k])
    return len(topk & gold_pids) / len(gold_pids)


# ---------- QA ----------

def normalize_answer(s: str) -> str:
    def remove_articles(t):
        return re.sub(r"\b(a|an|the)\b", " ", t)

    def white_space_fix(t):
        return " ".join(t.split())

    def remove_punc(t):
        return "".join(ch for ch in t if ch not in set(string.punctuation))

    def lower(t):
        return t.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s or ""))))


def _f1(pred: str, gold: str) -> float:
    pt = normalize_answer(pred).split()
    gt = normalize_answer(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec = same / len(pt)
    rec = same / len(gt)
    return 2 * prec * rec / (prec + rec)


def _em(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def qa_f1(pred: str, golds: list[str]) -> float:
    return max((_f1(pred, g) for g in golds), default=0.0)


def qa_em(pred: str, golds: list[str]) -> float:
    return max((_em(pred, g) for g in golds), default=0.0)


def aggregate(scores: list[float]) -> float:
    return sum(scores) / len(scores) if scores else 0.0
