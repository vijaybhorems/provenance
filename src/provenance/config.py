"""All tunable parameters in one place.

Every eval run serialises this object into its report, so each number in
docs/RESULTS.md can be traced back to the exact configuration that produced it.
Defaults are the provisional choices from docs/DECISIONS.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The OpenAI, Cohere and Anthropic SDKs read their keys from the process environment,
# so put .env into it. Variables already set in the shell take precedence.
load_dotenv(PROJECT_ROOT / ".env", override=False)

RetrievalMode = Literal["keyword", "semantic", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_prefix="PROVENANCE_", extra="ignore"
    )

    # --- data -------------------------------------------------------------
    dataset_dir: Path = PROJECT_ROOT / "data/raw/EnterpriseRAG-Bench"
    work_dir: Path = PROJECT_ROOT / "data/work"

    # --- chunking (DECISIONS §3) -------------------------------------------
    chunk_tokens: int = 512
    chunk_overlap_tokens: int = 64
    chunk_header: bool = True  # prepend the doc header to every chunk
    max_header_tokens: int = 120

    # --- embeddings (DECISIONS §4) -----------------------------------------
    embedding_model: str = "text-embedding-3-large"
    embedding_dims: int = 1024
    embedding_batch_size: int = 256
    # Query embeddings skip the sqlite cache by default: exact repeat questions are rare, and a
    # cache hit hides the ~200 ms OpenAI round trip from latency evals (measured, RESULTS §3).
    query_embedding_cache: bool = False

    # --- qdrant (DECISIONS §5) ---------------------------------------------
    qdrant_url: str = Field("http://localhost:6333", validation_alias="QDRANT_URL")
    qdrant_api_key: str | None = Field(None, validation_alias="QDRANT_API_KEY")
    collection: str = "erb_dev"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128
    hnsw_ef: int = 128
    quantization: bool = True
    quantization_oversampling: float = 2.0
    sparse_model: str = "Qdrant/bm25"

    # --- retrieval (DECISIONS §6) ------------------------------------------
    retrieval_mode: RetrievalMode = "hybrid"
    fusion: Literal["rrf", "dbsf"] = "rrf"
    prefetch_limit: int = 100  # candidates per first-stage retriever
    rerank: bool = True
    rerank_model: str = "rerank-v4.0-pro"
    # 200, not 50: +4.4 recall@10 on all 470 questions (semantic +12), +3.1 fact recall end to end,
    # for ~+0.3 s and at least 2x rerank billing (Cohere bills per 100 documents) (RESULTS §8).
    rerank_candidates: int = 200
    # Extra candidates per BM25 query on the titles of the top first-stage documents (0 = off).
    # Retrieves the other side of a conflicting fact; ~10 ms, no extra API call (RESULTS §8).
    title_hop: int = 20
    title_hop_docs: int = 3  # how many top first-stage documents' titles to query
    final_k: int = 10  # chunks given to the generator
    max_chunks_per_doc: int = 3  # diversity cap so one long doc can't fill the context (0 = off)

    # --- generation (DECISIONS §7, §8) ---------------------------------------
    generation_model: str = "claude-opus-5-5"
    generation_effort: Literal["low", "medium", "high"] = "low"
    generation_max_tokens: int = 4000
    # 0 = no repair turn: uncited sentences are dropped. Measured on 100 questions: same quality,
    # P95 9.8 s vs 13.5 s and P99 13.3 s vs 25.3 s with a repair turn (RESULTS §2b).
    citation_retries: int = 0
    # Repair only when at least this fraction of the answer's characters is uncited; below it,
    # uncited sentences are dropped without a second model call. 0 = always repair (DECISIONS §7).
    repair_min_uncited_fraction: float = 0.0
    # Put each document's date (YYYY-MM-DD) in its citation title. Measured and rejected: no gain on
    # conflicting_info, -7 points fully correct on 100 questions (RESULTS §7). Kept off, for reproduction.
    citation_title_date: bool = False
    # Prompt asks the model to cite both documents when it says which one is more recent, so the
    # coverage check stops deleting the recency sentence. Measured: recency drops 11/20 -> 2/20, but
    # conflicting_info flat at 75%, 100q -3 pts, P95 +3 s. Not adopted (RESULTS §7).
    recency_cite_both: bool = False
    # Prompt tie-break: when documents disagree, the current answer comes from the most recent one.
    # Measured: conflicting_info flat at 75%, 100q 5-0 losses (recency leaks into earlier-context
    # questions). Not adopted (RESULTS §7).
    recency_prefer_newest: bool = False

    # --- evals --------------------------------------------------------------
    judge_model: str = "claude-opus-5-5"


def get_settings(**overrides) -> Settings:
    return Settings(**overrides)
