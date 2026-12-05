"""Keyword, semantic and hybrid retrieval, with optional Cohere reranking (DECISIONS §5, §6).

All three first-stage modes go through Qdrant's Query API, so they share filtering and
payloads, and comparing them in evals isolates only the retrieval signal:

  keyword : BM25 sparse vector              (exact terms: ticket keys, codenames, customers)
  semantic: dense vector                    (paraphrase, "semantic" questions)
  hybrid  : both as prefetches, fused in Qdrant with RRF or DBSF

Reranking then reads (query, chunk) pairs jointly with a cross-encoder and keeps final_k.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import cached_property

import cohere
from fastembed import SparseTextEmbedding
from qdrant_client import models

from .config import RetrievalMode, Settings
from .index import DENSE, SPARSE, dense_embedder, qdrant_client


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    text: str
    score: float
    rerank_score: float | None = None
    created_at: str | None = None


@dataclass
class RetrievalResult:
    hits: list[Hit]
    candidates: list[Hit]  # first-stage results before rerank (for diagnosing recall loss)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def doc_ids(self) -> list[str]:
        """Unique doc IDs in rank order: the unit gold labels and citations use."""
        return list(dict.fromkeys(h.doc_id for h in self.hits))


class _Timer:
    def __init__(self, timings: dict, name: str):
        self.t, self.name = timings, name

    def __enter__(self):
        self.start = time.perf_counter()

    def __exit__(self, *exc):
        self.t[self.name] = self.t.get(self.name, 0.0) + (time.perf_counter() - self.start) * 1000


class Retriever:
    def __init__(self, s: Settings):
        self.s = s
        self.client = qdrant_client(s)

    def warmup(self) -> None:
        """Load encoders and open connections before serving traffic.

        Measured: without this, every worker's first query pays ~470 ms of BM25 model
        loading, which on its own set the keyword-mode P99 (480 ms against a P50 of 11 ms).

        For dense/hybrid modes it also runs one real retrieval (no rerank), so the OpenAI and
        Qdrant connections are open before the first user request. Measured in the container,
        this does not remove first-request outliers: consecutive query embeddings on a warm
        instance still ranged 134-812 ms, which is OpenAI-side variance. Cohere is not warmed,
        because a rerank call is billed.
        """
        if self.s.retrieval_mode in ("semantic", "hybrid"):
            self.retrieve("warmup", rerank=False, final_k=1)
        else:
            self._sparse_query("warmup")
        self.client.get_collection(self.s.collection)

    @cached_property
    def sparse_model(self) -> SparseTextEmbedding:
        return SparseTextEmbedding(self.s.sparse_model)

    @cached_property
    def embedder(self):
        return dense_embedder(self.s)

    @cached_property
    def cohere(self) -> cohere.ClientV2:
        return cohere.ClientV2()

    # -- query encoders -------------------------------------------------------
    def _sparse_query(self, q: str) -> models.SparseVector:
        sv = next(iter(self.sparse_model.query_embed(q)))
        return models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())

    def _dense_params(self) -> models.SearchParams:
        return models.SearchParams(
            hnsw_ef=self.s.hnsw_ef,
            quantization=models.QuantizationSearchParams(
                rescore=True, oversampling=self.s.quantization_oversampling
            )
            if self.s.quantization
            else None,
        )

    @staticmethod
    def _filter(sources: list[str] | None) -> models.Filter | None:
        if not sources:
            return None
        return models.Filter(must=[models.FieldCondition(key="source", match=models.MatchAny(any=sources))])

    # -- main entry point -------------------------------------------------------
    def retrieve(
        self,
        query: str,
        mode: RetrievalMode | None = None,
        rerank: bool | None = None,
        final_k: int | None = None,
        sources: list[str] | None = None,
    ) -> RetrievalResult:
        s = self.s
        mode = mode or s.retrieval_mode
        rerank = s.rerank if rerank is None else rerank
        final_k = final_k or s.final_k
        # fetch extra candidates even without rerank, so the per-doc cap can still fill k
        first_k = max(s.rerank_candidates, final_k)
        flt = self._filter(sources)
        t: dict[str, float] = {}

        with _Timer(t, "encode"):
            sparse_q = self._sparse_query(query) if mode in ("keyword", "hybrid") else None
            dense_q = self.embedder.embed_query(query, use_cache=s.query_embedding_cache).tolist() if mode in ("semantic", "hybrid") else None

        with _Timer(t, "search"):
            if mode == "keyword":
                res = self.client.query_points(
                    s.collection, query=sparse_q, using=SPARSE, limit=first_k, query_filter=flt, with_payload=True
                )
            elif mode == "semantic":
                res = self.client.query_points(
                    s.collection,
                    query=dense_q,
                    using=DENSE,
                    limit=first_k,
                    query_filter=flt,
                    search_params=self._dense_params(),
                    with_payload=True,
                )
            else:
                fusion = models.Fusion.RRF if s.fusion == "rrf" else models.Fusion.DBSF
                res = self.client.query_points(
                    s.collection,
                    prefetch=[
                        models.Prefetch(
                            query=dense_q, using=DENSE, limit=s.prefetch_limit, filter=flt, params=self._dense_params()
                        ),
                        models.Prefetch(query=sparse_q, using=SPARSE, limit=s.prefetch_limit, filter=flt),
                    ],
                    query=models.FusionQuery(fusion=fusion),
                    limit=first_k,
                    with_payload=True,
                )
        candidates = [self._hit(p) for p in res.points]

        if s.title_hop and candidates and mode != "keyword":
            with _Timer(t, "title_hop"):
                candidates += self._title_hop(candidates, s.title_hop, flt)

        if rerank and candidates:
            with _Timer(t, "rerank"):
                rr = self._rerank_with_backoff(query, [c.text for c in candidates])
            ranked = [Hit(**{**candidates[r.index].__dict__, "rerank_score": r.relevance_score}) for r in rr.results]
        else:
            ranked = candidates
        hits = self._diversify(ranked, final_k, s.max_chunks_per_doc)
        return RetrievalResult(hits=hits, candidates=candidates, timings_ms=t)

    @staticmethod
    def _hit(p) -> Hit:
        return Hit(
            chunk_id=p.payload["chunk_id"],
            doc_id=p.payload["doc_id"],
            source=p.payload["source"],
            title=p.payload["title"],
            text=p.payload.get("display_text") or p.payload["text"],  # full header for rerank + LLM
            score=p.score,
            created_at=p.payload.get("created_at"),
        )

    def _title_hop(self, candidates: list[Hit], limit: int, flt: models.Filter | None) -> list[Hit]:
        """Second keyword queries on the titles of the top first-stage documents, to pull in
        related documents.

        Aimed at conflicting versions of a fact (RESULTS §8): the question often names an
        identifier that only one version contains (a ticket key), while the other version (the
        customer email about the same incident) shares the topic words of its title. Uses the
        top `title_hop_docs` documents, because the first-stage top 1 is not stable: query
        embeddings vary slightly between calls, and RRF can swap ranks 1 and 2. BM25 only, in
        one batched Qdrant call, with no extra embedding call. New chunks are appended, and
        the reranker scores them against the original question.
        """
        seen = {c.chunk_id for c in candidates}
        tops = list(dict.fromkeys((c.doc_id, c.title[:300]) for c in candidates))[: self.s.title_hop_docs]
        reqs = [
            models.QueryRequest(query=self._sparse_query(title), using=SPARSE, limit=limit, filter=flt, with_payload=True)
            for _, title in tops
        ]
        top_ids = {d for d, _ in tops}
        out = []
        for res in self.client.query_batch_points(self.s.collection, requests=reqs):
            for h in map(self._hit, res.points):
                if h.chunk_id not in seen and h.doc_id not in top_ids:
                    seen.add(h.chunk_id)
                    out.append(h)
        return out

    def _rerank_with_backoff(self, query: str, docs: list[str], attempts: int = 6):
        """Retry on HTTP 429. Trial keys allow 10 rerank calls/min, production keys 1,000/min.
        Time spent waiting here is counted in the rerank timing, so throttling shows up in latency."""
        for i in range(attempts):
            try:
                return self.cohere.rerank(model=self.s.rerank_model, query=query, documents=docs)
            except Exception as e:  # noqa: BLE001
                if getattr(e, "status_code", None) != 429 or i == attempts - 1:
                    raise
                time.sleep(min(60, 2 ** (i + 1)))

    @staticmethod
    def _diversify(ranked: list[Hit], k: int, cap: int) -> list[Hit]:
        """Take the top k chunks, allowing at most `cap` per document."""
        if cap <= 0:
            return ranked[:k]
        out, per_doc = [], {}
        for h in ranked:
            if per_doc.get(h.doc_id, 0) < cap:
                out.append(h)
                per_doc[h.doc_id] = per_doc.get(h.doc_id, 0) + 1
                if len(out) == k:
                    break
        return out
