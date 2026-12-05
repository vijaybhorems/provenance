"""Vector-index fidelity (DECISIONS §5): how much do approximate search settings lose?

For each question embedding we compare the top-k chunk IDs returned by
  exact  : brute-force over the float32 originals (Qdrant `exact=True`), the ground truth
  approx : HNSW with the given hnsw_ef, with or without int8 quantization + rescoring
ANN recall@k = |approx ∩ exact| / k. This isolates index error from retrieval quality:
a low score here means the index is dropping neighbours the embedding model found.
"""

from __future__ import annotations

import time

from qdrant_client import models

from ..config import Settings
from ..corpus import Question
from ..index import DENSE, dense_embedder, qdrant_client
from .metrics import latency_summary, mean


def run_ann_eval(
    s: Settings,
    questions: list[Question],
    k: int = 50,
    ef_values: tuple[int, ...] = (32, 64, 128, 256),
) -> dict:
    client = qdrant_client(s)
    vecs = dense_embedder(s).embed([q.question for q in questions])

    def search(v, params: models.SearchParams):
        t0 = time.perf_counter()
        res = client.query_points(s.collection, query=v.tolist(), using=DENSE, limit=k, search_params=params)
        return [p.id for p in res.points], (time.perf_counter() - t0) * 1000

    exact = [search(v, models.SearchParams(exact=True))[0] for v in vecs]
    out = {"k": k, "n": len(questions), "configs": []}
    for quant in ([True, False] if s.quantization else [False]):
        for ef in ef_values:
            qparams = models.QuantizationSearchParams(
                ignore=not quant, rescore=quant, oversampling=s.quantization_oversampling if quant else None
            )
            recalls, lats = [], []
            for v, truth in zip(vecs, exact):
                ids, ms = search(v, models.SearchParams(hnsw_ef=ef, quantization=qparams))
                recalls.append(len(set(ids) & set(truth)) / len(truth) if truth else 1.0)
                lats.append(ms)
            out["configs"].append(
                {"hnsw_ef": ef, "int8_quantization": quant, "ann_recall": mean(recalls), "latency_ms": latency_summary(lats)}
            )
    return out
