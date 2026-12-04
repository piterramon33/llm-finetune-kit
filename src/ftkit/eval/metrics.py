"""Automatic metrics. Pure Python, no model or network needed.

- ``escalation_*``: does the reply carry the ``[ESCALATE: ...]`` marker exactly when the
  reference does? Precision/recall/F1 treat "escalate" as the positive class.
- ``fact_recall``: share of required facts (order data, policy numbers) present in the reply,
  over examples that list facts. The most direct check of policy and data grounding.
- ``rouge_l`` / ``token_f1``: lexical overlap with the reference reply (rough signals only).
- ``format_ok``: the marker, if present, is a single well-formed final line.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from ftkit.prompts import parse_reply

_TOKEN_RE = re.compile(r"[a-z0-9$]+(?:[.'-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _f1(overlap: int, n_pred: int, n_ref: int) -> float:
    if overlap == 0:
        return 0.0
    precision, recall = overlap / n_pred, overlap / n_ref
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, reference: str) -> float:
    p, r = tokenize(prediction), tokenize(reference)
    return _f1(_lcs_len(p, r), len(p), len(r))


def token_f1(prediction: str, reference: str) -> float:
    p, r = tokenize(prediction), tokenize(reference)
    if not p or not r:
        return float(p == r)
    overlap = sum((Counter(p) & Counter(r)).values())
    return _f1(overlap, len(p), len(r))


def fact_recall(prediction: str, facts: Iterable[str]) -> float | None:
    facts = [f for f in facts if f]
    if not facts:
        return None
    pred = " ".join(prediction.lower().split())
    return sum(" ".join(f.lower().split()) in pred for f in facts) / len(facts)


@dataclass
class EvalExample:
    prediction: str
    reference: str
    gold_escalate: bool
    facts: list[str] = field(default_factory=list)
    intent: str = "unknown"


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def compute_metrics(examples: list[EvalExample]) -> dict[str, float | int]:
    """Aggregate metrics for one model arm."""
    n = len(examples)
    if n == 0:
        return {"n": 0}
    tp = fp = fn = tn = 0
    rouge = tf1 = fmt = words = 0.0
    fact_scores: list[float] = []
    for ex in examples:
        parsed = parse_reply(ex.prediction)
        ref_text = parse_reply(ex.reference).text
        if parsed.escalate and ex.gold_escalate:
            tp += 1
        elif parsed.escalate:
            fp += 1
        elif ex.gold_escalate:
            fn += 1
        else:
            tn += 1
        rouge += rouge_l_f1(parsed.text, ref_text)
        tf1 += token_f1(parsed.text, ref_text)
        fmt += parsed.well_formed
        words += len(parsed.text.split())
        fr = fact_recall(parsed.text, ex.facts)
        if fr is not None:
            fact_scores.append(fr)
    precision, recall = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    return {
        "n": n,
        "escalation_accuracy": round((tp + tn) / n, 4),
        "escalation_precision": round(precision, 4),
        "escalation_recall": round(recall, 4),
        "escalation_f1": round(_safe_div(2 * precision * recall, precision + recall), 4),
        "fact_recall": round(sum(fact_scores) / len(fact_scores), 4) if fact_scores else 0.0,
        "fact_examples": len(fact_scores),
        "rouge_l": round(rouge / n, 4),
        "token_f1": round(tf1 / n, 4),
        "format_ok": round(fmt / n, 4),
        "avg_words": round(words / n, 1),
    }
