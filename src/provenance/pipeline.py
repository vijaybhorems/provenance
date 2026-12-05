"""retrieve -> rerank -> generate -> validate citations (-> one repair turn).

A plain function rather than a LangGraph graph: it is a straight line with one bounded
retry, and plain code is easier to profile for P99 (DECISIONS §8).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .config import RetrievalMode, Settings
from .generate import Answer, Generator
from .retrieval import Retriever
from .tracing import span


@dataclass
class QAResult:
    question: str
    answer: Answer
    retrieved_doc_ids: list[str]
    candidate_doc_ids: list[str]
    timings_ms: dict[str, float]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cited_doc_ids"] = self.answer.cited_doc_ids
        return d


class QAPipeline:
    def __init__(self, s: Settings):
        self.s = s
        self.retriever = Retriever(s)
        self.generator = Generator(s)

    def ask(
        self,
        question: str,
        mode: RetrievalMode | None = None,
        rerank: bool | None = None,
        sources: list[str] | None = None,
    ) -> QAResult:
        t0 = time.perf_counter()
        with span("qa", question=question, mode=mode or self.s.retrieval_mode):
            with span("retrieve") as sp:
                r = self.retriever.retrieve(question, mode=mode, rerank=rerank, sources=sources)
                if sp is not None:
                    sp.set_attribute("retrieved_doc_ids", ",".join(r.doc_ids))
            with span("generate"):
                ans = self.generator.answer(question, r.hits)
        timings = {**r.timings_ms, **ans.timings_ms, "total": (time.perf_counter() - t0) * 1000}
        return QAResult(
            question=question,
            answer=ans,
            retrieved_doc_ids=r.doc_ids,
            candidate_doc_ids=list(dict.fromkeys(h.doc_id for h in r.candidates)),
            timings_ms=timings,
        )
