"""FastAPI service.

POST /ask    {question, mode?, sources?} -> answer with numbered citations
GET  /health
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .config import RetrievalMode, get_settings
from .pipeline import QAPipeline
from .tracing import setup_tracing

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["tracing"] = setup_tracing()
    _state["pipeline"] = QAPipeline(get_settings())
    await run_in_threadpool(_state["pipeline"].retriever.warmup)  # keep model loading out of P99
    yield


app = FastAPI(title="Provenance", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: RetrievalMode | None = None
    sources: list[str] | None = Field(None, description="Restrict to source types, e.g. ['jira','confluence']")


class CitationOut(BaseModel):
    n: int
    doc_id: str
    source: str
    title: str
    quote: str


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[CitationOut]
    retrieved_doc_ids: list[str]
    timings_ms: dict[str, float]


@app.get("/health")
def health():
    p: QAPipeline | None = _state.get("pipeline")
    if p is None:
        raise HTTPException(503, "starting")
    try:
        info = p.retriever.client.get_collection(p.s.collection)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"qdrant unavailable: {e}") from e
    return {"status": "ok", "collection": p.s.collection, "points": info.points_count, "tracing": _state["tracing"]}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    p: QAPipeline = _state["pipeline"]
    r = await run_in_threadpool(p.ask, req.question, req.mode, None, req.sources)
    return AskResponse(
        answer=r.answer.text,
        abstained=r.answer.abstained,
        citations=[
            CitationOut(n=c.n, doc_id=c.doc_id, source=c.source, title=c.title, quote=c.cited_text)
            for c in r.answer.citations
        ],
        retrieved_doc_ids=r.retrieved_doc_ids,
        timings_ms=r.timings_ms,
    )
