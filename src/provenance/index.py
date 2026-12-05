"""Qdrant collection layout and ingestion (DECISIONS §5).

One collection, two named vectors per chunk:
  dense : text-embedding-3-large (Matryoshka-truncated), cosine, HNSW, int8 quantized
  bm25  : sparse BM25 term weights from fastembed, with IDF computed by Qdrant (modifier=IDF)

Named vectors are optional per point. That means the keyword index can be built and
evaluated before any embedding money is spent, and dense vectors added later with
`update_vectors` (`ingest(..., dense=True, sparse=False)`).
"""

from __future__ import annotations

import uuid
from typing import Iterable, Iterator

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from tqdm import tqdm

from .chunking import Chunk, chunk_document
from .config import Settings
from .corpus import Corpus
from .embeddings import DenseEmbedder

DENSE, SPARSE = "dense", "bm25"
_NS = uuid.UUID("6f1c2a4e-7b1d-4e57-9f0a-5b9b8d6a1c33")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


def qdrant_client(s: Settings) -> QdrantClient:
    return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=120)


def dense_embedder(s: Settings) -> DenseEmbedder:
    return DenseEmbedder(
        s.embedding_model, s.embedding_dims, s.work_dir / "embedding_cache.sqlite", s.embedding_batch_size
    )


def create_collection(client: QdrantClient, s: Settings, recreate: bool = False) -> None:
    if client.collection_exists(s.collection):
        if not recreate:
            return
        client.delete_collection(s.collection)

    quant = (
        models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)
        )
        if s.quantization
        else None
    )
    client.create_collection(
        s.collection,
        vectors_config={
            DENSE: models.VectorParams(
                size=s.embedding_dims,
                distance=models.Distance.COSINE,
                # with quantization the int8 copy lives in RAM and float32 originals on disk
                on_disk=s.quantization,
                hnsw_config=models.HnswConfigDiff(m=s.hnsw_m, ef_construct=s.hnsw_ef_construct),
            )
        },
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        quantization_config=quant,
    )
    for field in ("source", "doc_id"):
        client.create_payload_index(s.collection, field, models.PayloadSchemaType.KEYWORD)


def iter_chunks(corpus: Corpus, doc_ids: list[str], s: Settings) -> Iterator[Chunk]:
    for doc in corpus.iter(doc_ids):
        yield from chunk_document(
            doc, s.chunk_tokens, s.chunk_overlap_tokens, s.chunk_header, s.max_header_tokens
        )


def _batches(it: Iterable[Chunk], n: int) -> Iterator[list[Chunk]]:
    batch: list[Chunk] = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def ingest(
    s: Settings,
    doc_ids: list[str],
    dense: bool = True,
    sparse: bool = True,
    recreate: bool = False,
    batch_size: int = 256,
) -> dict:
    client = qdrant_client(s)
    create_collection(client, s, recreate=recreate)
    corpus = Corpus(s.dataset_dir)
    sparse_model = SparseTextEmbedding(s.sparse_model) if sparse else None
    embedder = dense_embedder(s) if dense else None

    n_chunks = 0
    for batch in tqdm(_batches(iter_chunks(corpus, doc_ids, s), batch_size), desc="indexing", unit="batch"):
        texts = [c.embed_text for c in batch]
        vecs: list[dict] = [{} for _ in batch]
        if sparse_model:
            for v, sv in zip(vecs, sparse_model.embed(texts, batch_size=batch_size)):
                v[SPARSE] = models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())
        if embedder:
            for v, dv in zip(vecs, embedder.embed(texts)):
                v[DENSE] = dv.tolist()

        if sparse:  # full upsert (payload + whatever vectors we have)
            client.upsert(
                s.collection,
                points=[
                    models.PointStruct(id=point_id(c.chunk_id), vector=v, payload=c.payload())
                    for c, v in zip(batch, vecs)
                ],
                wait=False,
            )
        else:  # add dense vectors to points that already exist
            client.update_vectors(
                s.collection,
                points=[models.PointVectors(id=point_id(c.chunk_id), vector=v) for c, v in zip(batch, vecs)],
                wait=False,
            )
        n_chunks += len(batch)
    return {"n_docs": len(doc_ids), "n_chunks": n_chunks, "collection": s.collection}
