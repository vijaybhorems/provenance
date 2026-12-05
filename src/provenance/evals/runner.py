"""Eval runners. Every run writes runs/<timestamp>-<kind>-<label>.json containing the full
Settings, per-question rows, and aggregates (overall and per question type)."""

from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from ..config import PROJECT_ROOT, RetrievalMode, Settings
from ..corpus import Question
from ..pipeline import QAPipeline
from ..retrieval import Retriever
from .factuality import FactualityJudge
from .metrics import context_precision, latency_summary, mean, mrr, precision_at_k, recall_at_k

RUNS = PROJECT_ROOT / "runs"


def sample_questions(questions: list[Question], n: int | None, seed: int = 0) -> list[Question]:
    """Stratified by question type, so a small sample still covers every category."""
    if not n or n >= len(questions):
        return questions
    by: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        by[q.question_type].append(q)
    rng = random.Random(seed)
    out: list[Question] = []
    for qs in by.values():
        k = max(1, round(n * len(qs) / len(questions)))
        out.extend(rng.sample(qs, min(k, len(qs))))
    return sorted(out, key=lambda q: q.question_id)


def _ranked_docs(chunk_doc_ids: list[str], k: int) -> list[str]:
    return list(dict.fromkeys(chunk_doc_ids[:k]))


def _aggregate(rows: list[dict], keys: list[str]) -> dict:
    agg = {"overall": {k: mean(r.get(k) for r in rows) for k in keys} | {"n": len(rows)}}
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["question_type"]].append(r)
    agg["by_type"] = {t: {k: mean(r.get(k) for r in rs) for k in keys} | {"n": len(rs)} for t, rs in sorted(by.items())}
    return agg


def _write(kind: str, label: str, s: Settings, payload: dict) -> Path:
    RUNS.mkdir(exist_ok=True)
    path = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}-{kind}-{label}.json"
    clean = json.loads(json.dumps(payload, default=str), parse_constant=lambda c: None)
    path.write_text(json.dumps({"kind": kind, "label": label, "settings": s.model_dump(mode="json"), **clean}, indent=2))
    return path


def run_retrieval_eval(
    s: Settings,
    questions: list[Question],
    mode: RetrievalMode,
    rerank: bool,
    ks: tuple[int, ...] = (5, 10, 20),
    label: str | None = None,
    concurrency: int = 4,
) -> tuple[dict, Path]:
    retriever = Retriever(s.model_copy(update={"retrieval_mode": mode}))
    retriever.warmup()  # measure steady-state latency; cold start is reported separately
    qs = [q for q in questions if q.expected_doc_ids]  # no gold docs -> nothing to score
    max_k = max(ks)

    def one(q: Question) -> dict:
        r = retriever.retrieve(q.question, mode=mode, rerank=rerank, final_k=max_k)
        chunk_docs = [h.doc_id for h in r.hits]
        cand_docs = list(dict.fromkeys(h.doc_id for h in r.candidates))
        row = {"question_id": q.question_id, "question_type": q.question_type,
               "gold": q.expected_doc_ids, "ranked": _ranked_docs(chunk_docs, max_k),
               "latency_ms": sum(r.timings_ms.values()), "timings_ms": r.timings_ms,
               # first-stage recall: an upper bound on what reranking can recover
               "candidate_recall": recall_at_k(q.expected_doc_ids, cand_docs)}
        for k in ks:
            ranked = _ranked_docs(chunk_docs, k)
            row[f"recall@{k}"] = recall_at_k(q.expected_doc_ids, ranked)
            row[f"precision@{k}"] = precision_at_k(q.expected_doc_ids, ranked)
            row[f"ctx_precision@{k}"] = context_precision(q.expected_doc_ids, ranked)
        row["mrr"] = mrr(q.expected_doc_ids, _ranked_docs(chunk_docs, max_k))
        return row

    with ThreadPoolExecutor(concurrency) as pool:
        rows = list(tqdm(pool.map(one, qs), total=len(qs), desc=f"retrieval[{mode}{'+rr' if rerank else ''}]"))

    keys = [f"{m}@{k}" for k in ks for m in ("recall", "precision", "ctx_precision")] + ["mrr", "candidate_recall"]
    stages = sorted({k for r in rows for k in r["timings_ms"]})
    result = {
        "mode": mode, "rerank": rerank, "concurrency": concurrency,
        "metrics": _aggregate(rows, keys),
        "latency_ms": {"total": latency_summary([r["latency_ms"] for r in rows])}
        | {st: latency_summary([r["timings_ms"].get(st, math.nan) for r in rows]) for st in stages},
        "rows": rows,
    }
    path = _write("retrieval", label or f"{mode}{'-rerank' if rerank else ''}", s, result)
    return result, path


def run_e2e_eval(
    s: Settings,
    questions: list[Question],
    label: str | None = None,
    concurrency: int = 4,
    judge: bool = True,
) -> tuple[dict, Path]:
    pipeline = QAPipeline(s)
    pipeline.retriever.warmup()
    judge_ = FactualityJudge(s.judge_model) if judge else None

    def one(q: Question) -> dict:
        t0 = time.perf_counter()
        try:
            r = pipeline.ask(q.question)
        except Exception as e:  # noqa: BLE001 - record failures; they count against the system
            return {"question_id": q.question_id, "question_type": q.question_type, "error": repr(e),
                    "latency_ms": (time.perf_counter() - t0) * 1000}
        a = r.answer
        k = s.final_k
        row = {
            "question_id": q.question_id, "question_type": q.question_type, "question": q.question,
            "answer": a.text, "abstained": a.abstained, "gold_answer": q.gold_answer,
            "gold": q.expected_doc_ids, "retrieved": r.retrieved_doc_ids, "cited": a.cited_doc_ids,
            "citations": [c.__dict__ for c in a.citations],
            "retries": a.retries, "dropped_uncited": len(a.dropped_uncited), "dropped_text": a.dropped_uncited, "invalid_citations": a.invalid_citations,
            "latency_ms": r.timings_ms["total"], "timings_ms": r.timings_ms, "usage": a.usage,
            f"recall@{k}": recall_at_k(q.expected_doc_ids, r.retrieved_doc_ids),
            f"ctx_precision@{k}": context_precision(q.expected_doc_ids, r.retrieved_doc_ids),
            # of the documents the answer cites, how many are gold? (citation precision)
            "citation_precision": precision_at_k(q.expected_doc_ids, a.cited_doc_ids),
            "citation_recall": recall_at_k(q.expected_doc_ids, a.cited_doc_ids),
        }
        if judge_:
            row |= judge_.judge(q, a.text, a.abstained)
        return row

    with ThreadPoolExecutor(concurrency) as pool:
        rows = list(tqdm(pool.map(one, questions), total=len(questions), desc="e2e"))

    ok = [r for r in rows if "error" not in r]
    k = s.final_k
    keys = ["fact_recall", "correct", "contradiction", f"recall@{k}", f"ctx_precision@{k}",
            "citation_precision", "citation_recall", "abstained", "retries", "dropped_uncited"]
    for r in ok:  # bools -> floats for averaging
        for key in ("correct", "contradiction", "abstained"):
            if key in r:
                r[key] = float(r[key])
    stages = sorted({st for r in ok for st in r["timings_ms"]})
    result = {
        "concurrency": concurrency, "n_errors": len(rows) - len(ok),
        "metrics": _aggregate(ok, keys),
        "latency_ms": {st: latency_summary([r["timings_ms"].get(st, math.nan) for r in ok]) for st in stages},
        "rows": rows,
    }
    path = _write("e2e", label or "e2e", s, result)
    # Benchmark-native answer file, for the official metrics_based_eval script
    with open(path.with_suffix(".answers.jsonl"), "w") as f:
        for r in ok:
            f.write(json.dumps({"question_id": r["question_id"], "answer": r["answer"],
                                "document_ids": r["cited"] or r["retrieved"]}) + "\n")
    return result, path
