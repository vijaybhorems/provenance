"""Copy the local `erb_dev` collection to Qdrant Cloud without re-embedding anything.

Reads QDRANT_CLOUD_URL and QDRANT_CLOUD_API_KEY from .env (never printed). Same vectors,
payloads and point IDs as the local collection; the layout is tuned for a small node:

  dense  : int8 copy in RAM (~200 MB at 195k x 1024-d), float32 originals on disk
  bm25   : sparse index on disk (saves several hundred MB of RAM, small latency cost)
  payload: on disk (~750 MB of chunk text would not fit a 1 GB free-tier node in RAM)

Uses gRPC (binary protobuf), which moves ~3x fewer bytes than JSON for float vectors.
Idempotent: re-running upserts the same IDs. Usage: uv run python deploy/migrate_to_cloud.py
"""

from __future__ import annotations

import os
import time

from qdrant_client import QdrantClient, models
from tqdm import tqdm

from provenance.config import get_settings
from provenance.index import DENSE, SPARSE, qdrant_client

BATCH = 256


def cloud_client() -> QdrantClient:
    url, key = os.environ.get("QDRANT_CLOUD_URL"), os.environ.get("QDRANT_CLOUD_API_KEY")
    if not url or not key:
        raise SystemExit("Set QDRANT_CLOUD_URL and QDRANT_CLOUD_API_KEY in .env")
    return QdrantClient(url=url, api_key=key, prefer_grpc=True, timeout=120)


def create_cloud_collection(dst: QdrantClient, s) -> None:
    if dst.collection_exists(s.collection):
        return
    dst.create_collection(
        s.collection,
        vectors_config={
            DENSE: models.VectorParams(
                size=s.embedding_dims,
                distance=models.Distance.COSINE,
                on_disk=True,
                hnsw_config=models.HnswConfigDiff(m=s.hnsw_m, ef_construct=s.hnsw_ef_construct),
            )
        },
        sparse_vectors_config={
            SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF, index=models.SparseIndexParams(on_disk=True))
        },
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)
        ),
        on_disk_payload=True,
    )
    for field in ("source", "doc_id"):
        dst.create_payload_index(s.collection, field, models.PayloadSchemaType.KEYWORD)


def main() -> None:
    s = get_settings()
    src, dst = qdrant_client(s), cloud_client()
    create_cloud_collection(dst, s)
    total = src.count(s.collection).count
    offset = None
    with tqdm(total=total, unit="pt") as bar:
        while True:
            pts, offset = src.scroll(s.collection, limit=BATCH, offset=offset, with_payload=True, with_vectors=True)
            if not pts:
                break
            batch = [models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in pts]
            for attempt in range(6):
                try:
                    dst.upsert(s.collection, points=batch, wait=True)
                    break
                except Exception:  # noqa: BLE001 - transient network/timeouts; upsert is idempotent
                    if attempt == 5:
                        raise
                    time.sleep(2 ** attempt)
            bar.update(len(pts))
            if offset is None:
                break
    stored = dst.count(s.collection).count
    print({"collection": s.collection, "source_points": total, "cloud_points": stored})
    if stored != total:
        raise SystemExit(f"incomplete: {stored} of {total}")


if __name__ == "__main__":
    main()
