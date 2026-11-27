"""Persistent store: FAISS (dense) + BM25 (sparse, rebuilt on load) + chunks.json + index_meta.json."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

import config


@dataclass(frozen=True)
class Paths:
    index: Path = config.INDEX_PATH
    chunks: Path = config.CHUNKS_PATH
    meta: Path = config.META_PATH

    @staticmethod
    def under(directory: Path) -> "Paths":
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        return Paths(directory / "rag_index.faiss", directory / "chunks.json", directory / "index_meta.json")


def embed_text(c: dict) -> str:
    """Text that is embedded / reranked / BM25-indexed (section heading gives context)."""
    if c.get("section") and c["type"] == "text":
        return f"{c['section']}. {c['text']}"
    return c["text"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Store:
    def __init__(self, paths: Paths):
        self.paths = paths
        self.index = None
        self.chunks: list[dict] = []
        self.meta: dict = {"sources": {}}
        self._bm25 = None

    @classmethod
    def load(cls, paths: Paths) -> "Store":
        s = cls(paths)
        if paths.index.exists() and paths.chunks.exists():
            s.index = faiss.read_index(str(paths.index))
            s.chunks = json.loads(paths.chunks.read_text("utf-8"))
            if paths.meta.exists():
                s.meta = json.loads(paths.meta.read_text("utf-8"))
            if s.index.ntotal != len(s.chunks):
                raise RuntimeError("rag_index.faiss and chunks.json are out of sync - rebuild with --rebuild")
        return s

    def save(self) -> None:
        if self.index is None:
            return
        faiss.write_index(self.index, str(self.paths.index))
        self.paths.chunks.write_text(json.dumps(self.chunks, ensure_ascii=False, indent=1), "utf-8")
        self.paths.meta.write_text(json.dumps(self.meta, indent=2), "utf-8")

    # -- mutation --------------------------------------------------------------
    def add(self, chunks: list[dict], vectors: np.ndarray) -> None:
        if not chunks:
            return
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])   # exact search; fine up to ~1e5 chunks
        self.index.add(vectors)
        self.chunks += chunks
        self._bm25 = None

    def remove_source(self, source: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c["source"] != source]
        self.meta.get("sources", {}).pop(source, None)
        if self.index is None or len(keep) == len(self.chunks):
            return
        vecs = self.index.reconstruct_n(0, self.index.ntotal)
        new = faiss.IndexFlatIP(self.index.d)
        if keep:
            new.add(np.ascontiguousarray(vecs[keep]))
        self.index, self.chunks = new, [self.chunks[i] for i in keep]
        self._bm25 = None

    # -- search ----------------------------------------------------------------
    def dense_search(self, qvec: np.ndarray, n: int) -> list[tuple[int, float]]:
        if self.index is None or self.index.ntotal == 0:
            return []
        scores, ids = self.index.search(qvec, min(n, self.index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def bm25_search(self, query: str, n: int) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi([tokenize(embed_text(c)) or ["_"] for c in self.chunks])
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def vector(self, i: int) -> np.ndarray:
        return self.index.reconstruct(int(i))
