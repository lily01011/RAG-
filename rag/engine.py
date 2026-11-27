"""RAG facade: retrieve -> gate -> prompt -> generate -> validate citations."""
from __future__ import annotations

import time
from types import SimpleNamespace

import config
from rag.prompts import REFUSAL, build_messages, is_refusal, validate_citations
from rag.retriever import Reranker, Retriever
from rag.store import Paths, Store
from rag.vision import Vision


class RAG:
    def __init__(self, paths: Paths | None = None, embed_model: str | None = None,
                 profile: str | None = None, embedder=None, reranker=None, vision=None):
        self.paths = paths or Paths()
        self.profile = profile or config.PROFILE
        self.store = Store.load(self.paths)
        saved = self.store.meta.get("embed_model")
        if embed_model and saved and embed_model != saved:
            raise ValueError(f"Index was built with {saved}, not {embed_model}. Rebuild the index.")
        self.embed_model = embed_model or saved or config.EMBED_MODEL
        self._embedder, self._reranker, self._vision = embedder, reranker, vision
        self._generator = self._retriever = None

    # lazy heavy objects ------------------------------------------------------
    @property
    def embedder(self):
        if self._embedder is None:
            from rag.embedder import Embedder
            self._embedder = Embedder(self.embed_model)
        return self._embedder

    def get_reranker(self):
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    @property
    def vision(self):
        if self._vision is None:
            self._vision = Vision()
        return self._vision

    @property
    def generator(self):
        if self._generator is None:
            from rag.generator import Generator
            self._generator = Generator(config.PROFILES[self.profile])
        return self._generator

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = Retriever(self.store, self.embedder, self.get_reranker)
        return self._retriever

    def reload(self):
        self.store = Store.load(self.paths)
        self._retriever = None

    # core --------------------------------------------------------------------
    def _prepare(self, question, k=None, hybrid=True, rerank=True, deep_look=False, gate=None):
        r = self.retriever.search(question, k=int(k or config.TOP_K),
                                  mode="hybrid" if hybrid else "dense", rerank=rerank)
        thr = gate if gate is not None else (
            config.GATE_RERANK if r.gate_stage == "rerank" else config.GATE_DENSE)
        refused = (not r.hits) or r.relevance < thr
        hits, messages = [dict(h) for h in r.hits], None
        if not refused:
            top = hits[0]
            if deep_look and top["type"] == "figure" and top.get("image_path") and self.vision.available:
                note = self.vision.ask_about(config.ROOT / top["image_path"], question)
                if note:
                    top["text"] += "\nDirect visual inspection of the figure: " + note
            messages, hits = build_messages(question, hits, self.generator.count_tokens,
                                            config.CONTEXT_TOKEN_BUDGET)
        return SimpleNamespace(retrieval=r, hits=hits, messages=messages, refused=refused, threshold=thr)

    @staticmethod
    def _finish(p, text, gen_time):
        cit = ({"valid": [], "invalid": [], "uncited": False} if p.refused
               else validate_citations(text, len(p.hits)))
        tm = dict(p.retrieval.timings)
        tm["generate"] = gen_time
        tm["total"] = tm.get("total", 0.0) + gen_time
        return {"answer": text, "refused": p.refused or is_refusal(text), "hits": p.hits,
                "citations": cit, "timings": tm, "relevance": p.retrieval.relevance,
                "gate_stage": p.retrieval.gate_stage, "threshold": p.threshold}

    def answer(self, question, **opts) -> dict:
        p = self._prepare(question, **opts)
        if p.refused:
            return self._finish(p, REFUSAL, 0.0)
        t = time.perf_counter()
        text = self.generator.generate(p.messages)
        return self._finish(p, text, time.perf_counter() - t)

    def answer_stream(self, question, **opts):
        """Yields (partial_text, None) while generating, then (final_text, info)."""
        p = self._prepare(question, **opts)
        if p.refused:
            yield REFUSAL, self._finish(p, REFUSAL, 0.0)
            return
        t, text = time.perf_counter(), ""
        for text in self.generator.stream(p.messages):
            yield text, None
        yield text, self._finish(p, text, time.perf_counter() - t)
