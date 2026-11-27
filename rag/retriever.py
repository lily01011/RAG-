"""Hybrid retrieval: dense + BM25 -> Reciprocal Rank Fusion -> cross-encoder rerank."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import config
from rag.store import Store, embed_text


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum 1/(k + rank). Robust, needs no score calibration."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


class Reranker:
    def __init__(self, name: str = config.RERANK_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name, max_length=512)

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        s = np.asarray(self.model.predict([(query, t) for t in texts], batch_size=16), dtype=float)
        if s.size and (s.min() < 0 or s.max() > 1):      # raw logits -> probability
            s = 1.0 / (1.0 + np.exp(-s))
        return s


@dataclass
class Retrieval:
    hits: list[dict]
    trace: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    relevance: float = 0.0
    gate_stage: str = "dense"       # which score `relevance` is on: "rerank" | "dense"


class Retriever:
    def __init__(self, store: Store, embedder, get_reranker=None):
        self.store, self.embedder, self.get_reranker = store, embedder, get_reranker

    def search(self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = True,
               candidates: int | None = None) -> Retrieval:
        st, n = self.store, candidates or config.CANDIDATES
        if not st.chunks:
            return Retrieval([], timings={"total": 0.0})
        t0 = time.perf_counter()
        tm: dict[str, float] = {}

        qv = self.embedder.encode_query(query)
        tm["embed"] = time.perf_counter() - t0

        t = time.perf_counter()
        dense = st.dense_search(qv, n) if mode in ("dense", "hybrid") else []
        sparse = st.bm25_search(query, n) if mode in ("bm25", "hybrid") else []
        tm["search"] = time.perf_counter() - t

        if mode == "hybrid":
            ranked = rrf([[i for i, _ in dense], [i for i, _ in sparse]])[:n]
        else:
            ranked = dense if mode == "dense" else sparse
        ids = [i for i, _ in ranked]
        dscore = {i: float(st.vector(i) @ qv[0]) for i in ids}
        trace = {"dense": dense, "bm25": sparse, "fused": ranked}

        use_rr = bool(rerank and ids and self.get_reranker)
        if use_rr:
            t = time.perf_counter()
            s = self.get_reranker().score(query, [embed_text(st.chunks[i]) for i in ids])
            order = sorted(zip(ids, s.tolist()), key=lambda x: -x[1])
            tm["rerank"] = time.perf_counter() - t
            trace["rerank"] = order
            final = order[:k]
        else:
            final = ranked[:k]

        hits = [{**st.chunks[i], "idx": int(i), "score": float(sc), "dense_score": dscore[i],
                 "rerank_score": float(sc) if use_rr else None} for i, sc in final]
        if not hits:
            relevance = 0.0
        elif use_rr:
            relevance = max(h["rerank_score"] for h in hits)
        else:
            relevance = max(h["dense_score"] for h in hits)
        tm["total"] = time.perf_counter() - t0
        return Retrieval(hits, trace, tm, relevance, "rerank" if use_rr else "dense")
