"""Redis caches — embedding cache + semantic response cache.

Two independent caches:

  EmbeddingCache  : key = sha256(query), value = pickled numpy embedding.
                    Saves the encode() step (~50ms CPU) on repeat queries.

  SemanticCache   : keyed by query embedding similarity. If a new query is
                    cosine-similar to a prior one (≥ threshold, default 0.92)
                    AND the (mode, strategy, rerank) tuple matches, we serve
                    the cached response.

If Redis is unreachable, both caches degrade to NullCache (every operation
is a no-op miss). The server keeps working; only the cache layer is bypassed.
"""
import hashlib
import json
import os
import pickle
from typing import Any

import numpy as np


CACHE_THRESHOLD = 0.92
SEM_CACHE_LIMIT = 1000   # max entries kept in memory; oldest dropped FIFO


class NullCache:
    """Used when Redis is unreachable. Every operation is a miss."""

    available = False
    threshold = CACHE_THRESHOLD

    def get_embedding(self, query: str) -> np.ndarray | None:
        return None

    def set_embedding(self, query: str, emb: np.ndarray) -> None:
        pass

    def lookup_response(self, query_emb: np.ndarray, mode: str, strategy: str, rerank: bool) -> dict | None:
        return None

    def store_response(self, query: str, query_emb: np.ndarray, response: dict,
                       mode: str, strategy: str, rerank: bool) -> None:
        pass

    def stats(self) -> dict:
        return {"available": False, "hits": 0, "misses": 0, "hit_rate": 0.0, "cached_entries": 0}


class RedisCache:
    """Active cache, backed by Redis for persistence and in-memory for fast similarity scan."""

    available = True
    threshold = CACHE_THRESHOLD

    def __init__(self, redis_client, threshold: float = CACHE_THRESHOLD):
        self.r = redis_client
        self.threshold = threshold
        self._sem_embeddings: list[np.ndarray] = []
        self._sem_meta: list[dict] = []
        self._load_sem_cache()

    def _load_sem_cache(self) -> None:
        """Pull persisted entries from Redis into the in-memory similarity matrix."""
        for key in self.r.scan_iter("semcache:entry:*"):
            try:
                data = json.loads(self.r.get(key))
                emb = np.array(data["embedding"], dtype=np.float32)
                meta = {k: data[k] for k in ("query", "response", "mode", "strategy", "rerank")}
                self._sem_embeddings.append(emb)
                self._sem_meta.append(meta)
            except (json.JSONDecodeError, KeyError):
                continue
        if self._sem_embeddings:
            print(f"  semcache: loaded {len(self._sem_embeddings)} entries from Redis")

    # --- embedding cache (sha256-keyed) ---

    @staticmethod
    def _embed_key(query: str) -> str:
        return f"embed:{hashlib.sha256(query.encode('utf-8')).hexdigest()}"

    def get_embedding(self, query: str) -> np.ndarray | None:
        raw = self.r.get(self._embed_key(query))
        if raw is None:
            return None
        return pickle.loads(raw)

    def set_embedding(self, query: str, emb: np.ndarray) -> None:
        self.r.set(self._embed_key(query), pickle.dumps(emb))

    # --- semantic response cache ---

    def lookup_response(self, query_emb: np.ndarray, mode: str, strategy: str, rerank: bool) -> dict | None:
        if not self._sem_embeddings:
            self.r.incr("semcache:stats:misses")
            return None

        matrix = np.stack(self._sem_embeddings)
        dots = matrix @ query_emb
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_emb)
        sims = np.where(norms > 0, dots / norms, 0.0)

        order = np.argsort(-sims)
        for idx in order:
            if sims[idx] < self.threshold:
                break
            meta = self._sem_meta[idx]
            if meta["mode"] == mode and meta["strategy"] == strategy and meta["rerank"] == rerank:
                self.r.incr("semcache:stats:hits")
                return {"response": meta["response"], "matched_query": meta["query"], "similarity": float(sims[idx])}

        self.r.incr("semcache:stats:misses")
        return None

    def store_response(self, query: str, query_emb: np.ndarray, response: dict,
                       mode: str, strategy: str, rerank: bool) -> None:
        idx = int(self.r.incr("semcache:next_id"))
        entry = {
            "query": query,
            "embedding": query_emb.tolist(),
            "response": response,
            "mode": mode,
            "strategy": strategy,
            "rerank": rerank,
        }
        self.r.set(f"semcache:entry:{idx}", json.dumps(entry))

        self._sem_embeddings.append(query_emb.astype(np.float32))
        self._sem_meta.append({k: entry[k] for k in ("query", "response", "mode", "strategy", "rerank")})

        # FIFO eviction once we exceed the in-memory limit
        if len(self._sem_embeddings) > SEM_CACHE_LIMIT:
            drop_n = len(self._sem_embeddings) - SEM_CACHE_LIMIT
            self._sem_embeddings = self._sem_embeddings[drop_n:]
            self._sem_meta = self._sem_meta[drop_n:]

    def stats(self) -> dict:
        hits = int(self.r.get("semcache:stats:hits") or 0)
        misses = int(self.r.get("semcache:stats:misses") or 0)
        total = hits + misses
        return {
            "available": True,
            "hits": hits,
            "misses": misses,
            "hit_rate": (hits / total) if total else 0.0,
            "cached_entries": len(self._sem_meta),
            "threshold": self.threshold,
        }


def build_cache() -> Any:
    """Try to connect to Redis; return RedisCache on success, NullCache on failure."""
    try:
        import redis
        url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        client = redis.Redis.from_url(url, decode_responses=False)
        client.ping()
        print(f"  redis: connected ({url})")
        return RedisCache(client)
    except Exception as e:
        print(f"  redis: unavailable ({e}) — caches disabled, server will work without them")
        return NullCache()
