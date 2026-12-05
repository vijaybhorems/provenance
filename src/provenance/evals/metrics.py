"""Retrieval and latency metrics (DECISIONS §9).

Retrieval is scored at the DOCUMENT level, because gold labels are doc IDs and
citations resolve to documents. `ranked` is the list of unique doc IDs, in the order
they first appear in the top-k chunks handed to the generator.
"""

from __future__ import annotations

import math


def recall_at_k(gold: list[str], ranked: list[str]) -> float:
    """Context recall: fraction of gold docs present in the context."""
    if not gold:
        return math.nan
    return len(set(gold) & set(ranked)) / len(set(gold))


def precision_at_k(gold: list[str], ranked: list[str]) -> float:
    if not gold or not ranked:
        return math.nan
    return len(set(gold) & set(ranked)) / len(ranked)


def context_precision(gold: list[str], ranked: list[str]) -> float:
    """Rank-aware context precision (RAGAS-style, with gold labels instead of an LLM).

    mean over relevant ranks i of precision@i. It is 1.0 when every gold doc in the
    context ranks above every non-gold doc. Missing gold docs are not penalised here;
    recall covers that.
    """
    if not gold:
        return math.nan
    g, hits, total = set(gold), 0, 0.0
    for i, d in enumerate(ranked, 1):
        if d in g:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def mrr(gold: list[str], ranked: list[str]) -> float:
    if not gold:
        return math.nan
    g = set(gold)
    return next((1.0 / i for i, d in enumerate(ranked, 1) if d in g), 0.0)


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile; P99 over few samples is noisy, so we always report n."""
    xs = sorted(v for v in values if v is not None and not math.isnan(v))
    if not xs:
        return math.nan
    rank = max(1, math.ceil(p / 100 * len(xs)))
    return xs[rank - 1]


def mean(values) -> float:
    xs = [v for v in values if v is not None and not math.isnan(v)]
    return sum(xs) / len(xs) if xs else math.nan


def latency_summary(values: list[float]) -> dict:
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "mean": mean(values),
    }
