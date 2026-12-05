"""Dense embeddings with text-embedding-3-large, plus an on-disk cache (DECISIONS §4).

The cache is keyed by sha256(model, dims, text). Re-indexing to try different Qdrant
parameters (HNSW, quantization, fusion) never pays for embeddings twice. Changing the
chunker changes the text, so it correctly misses the cache.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from openai import OpenAI


class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
        self._lock = threading.Lock()

    @staticmethod
    def key(model: str, dims: int, text: str) -> str:
        return hashlib.sha256(f"{model}|{dims}|{text}".encode()).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 900):  # sqlite parameter limit
            part = keys[i : i + 900]
            q = f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(part))})"
            with self._lock:
                rows = self._db.execute(q, part).fetchall()
            out.update({k: np.frombuffer(v, dtype=np.float32) for k, v in rows})
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO emb VALUES (?, ?)",
                [(k, v.astype(np.float32).tobytes()) for k, v in items.items()],
            )
            self._db.commit()


class DenseEmbedder:
    def __init__(
        self,
        model: str,
        dims: int,
        cache_path: Path,
        batch_size: int = 256,
        concurrency: int = 4,
    ):
        self.model, self.dims, self.batch_size, self.concurrency = model, dims, batch_size, concurrency
        self.client = OpenAI(max_retries=6)
        self.cache = EmbeddingCache(cache_path)

    def _call(self, texts: list[str]) -> list[np.ndarray]:
        resp = self.client.embeddings.create(model=self.model, input=texts, dimensions=self.dims)
        return [np.asarray(d.embedding, dtype=np.float32) for d in resp.data]

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [EmbeddingCache.key(self.model, self.dims, t) for t in texts]
        cached = self.cache.get_many(list(set(keys)))
        missing = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in cached))
        if missing:
            batches = [missing[i : i + self.batch_size] for i in range(0, len(missing), self.batch_size)]
            with ThreadPoolExecutor(self.concurrency) as pool:
                for batch, vecs in zip(batches, pool.map(self._call, batches)):
                    new = {EmbeddingCache.key(self.model, self.dims, t): v for t, v in zip(batch, vecs)}
                    self.cache.put_many(new)
                    cached.update(new)
        return np.stack([cached[k] for k in keys]) if keys else np.zeros((0, self.dims), np.float32)

    def embed_query(self, text: str, use_cache: bool = True) -> np.ndarray:
        if use_cache:
            return self.embed([text])[0]
        return self._call([text])[0]
