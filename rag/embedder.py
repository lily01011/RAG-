"""Sentence-Transformers wrapper producing L2-normalised float32 vectors (cosine = inner product)."""
from __future__ import annotations

import numpy as np


class Embedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.model = SentenceTransformer(name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.query_prefix = ("Represent this sentence for searching relevant passages: "
                             if "bge" in name.lower() and "-en" in name.lower() else "")

    def encode(self, texts, batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=show_progress)
        return np.ascontiguousarray(v, dtype="float32")

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([self.query_prefix + query])
