"""Evaluate retrieval and answer quality.

    python evaluate.py --mode ablation     # dense vs bm25 vs hybrid vs hybrid+rerank (fast, no LLM)
    python evaluate.py --mode gate         # refusal-threshold sweep on unanswerable questions
    python evaluate.py --mode answers      # generate answers: refusal, citations, latency, LLM judge
    python evaluate.py --mode grid         # chunk size x overlap x embedding model (rebuilds indexes)
    python evaluate.py --mode figures      # figure chunks on vs off

Test set: data/test_questions.json  ->  {id, type, question, gold:[{source,pages}], reference}
Types: factual | table | figure | multi | unanswerable (gold == []).
"""
from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import psutil

import config
from rag.engine import RAG

KS = (3, 5, 8)
CONFIGS = {"dense": ("dense", False), "bm25": ("bm25", False),
           "hybrid": ("hybrid", False), "hybrid+rerank": ("hybrid", True)}


# ---------------------------------------------------------------- relevance ---
def load_questions(path=config.TEST_QUESTIONS) -> list[dict]:
    return json.loads(open(path, encoding="utf-8").read())


def answerable(q: dict) -> bool:
    return bool(q.get("gold"))


def is_relevant(hit: dict, gold: list[dict]) -> bool:
    return any(hit["source"] == g["source"] and
               any(hit["page_start"] <= p <= hit["page_end"] for p in g["pages"]) for g in gold)


def gold_pages(gold) -> set:
    return {(g["source"], p) for g in gold for p in g["pages"]}


def per_question(rag: RAG, q: dict, mode: str, rerank: bool) -> dict:
    """Retrieval metrics at page level (a chunk is relevant if it covers a gold page)."""
    r = rag.retriever.search(q["question"], k=max(KS), mode=mode, rerank=rerank)
    row = {"id": q["id"], "type": q["type"], "latency": r.timings["total"], "relevance": r.relevance}
    if not answerable(q):
        return row
    flags = [is_relevant(h, q["gold"]) for h in r.hits]
    g = gold_pages(q["gold"])
    for k in KS:
        top = r.hits[:k]
        covered = {(h["source"], p) for h in top for p in range(h["page_start"], h["page_end"] + 1)}
        row[f"P@{k}"] = sum(flags[:k]) / k
        row[f"R@{k}"] = len(g & covered) / len(g)
    row["MRR"] = next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0)
    return row


def mean(rows, key):
    v = [r[key] for r in rows if key in r]
    return float(np.mean(v)) if v else float("nan")


def summarize(rows: list[dict]) -> dict:
    out = {f"{m}@{k}": round(mean(rows, f"{m}@{k}"), 3) for k in KS for m in ("P", "R")}
    out["MRR"] = round(mean(rows, "MRR"), 3)
    lat = [r["latency"] for r in rows]
    out["lat_p50_s"] = round(float(np.percentile(lat, 50)), 2)
    out["lat_p95_s"] = round(float(np.percentile(lat, 95)), 2)
    return out


# ------------------------------------------------------------------ modes -----
def run_ablation(rag: RAG, questions: list[dict]) -> list[dict]:
    rows = []
    for name, (mode, rr) in CONFIGS.items():
        res = [per_question(rag, q, mode, rr) for q in questions]
        rows.append({"config": name, **summarize([r for r in res])})
    return rows


def by_type(rag: RAG, questions: list[dict]) -> list[dict]:
    res = [per_question(rag, q, "hybrid", True) for q in questions if answerable(q)]
    out = []
    for t in sorted({r["type"] for r in res}):
        sub = [r for r in res if r["type"] == t]
        out.append({"type": t, "n": len(sub), "P@5": round(mean(sub, "P@5"), 3),
                    "R@5": round(mean(sub, "R@5"), 3), "MRR": round(mean(sub, "MRR"), 3)})
    return out


def gate_sweep(rag: RAG, questions: list[dict], thresholds=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)):
    res = [per_question(rag, q, "hybrid", True) for q in questions]
    ans = [r for r, q in zip(res, questions) if answerable(q)]
    una = [r for r, q in zip(res, questions) if not answerable(q)]
    rows = []
    for t in thresholds:
        rows.append({"threshold": t,
                     "unanswerable_refused": f"{sum(r['relevance'] < t for r in una)}/{len(una)}",
                     "answerable_wrongly_refused": f"{sum(r['relevance'] < t for r in ans)}/{len(ans)}"})
    return rows


JUDGE = ("You grade an answer to a question about ML documents.\nQuestion: {q}\n"
         "Reference answer: {ref}\nModel answer: {a}\n"
         "Score 0 (wrong or missing), 1 (partially correct), 2 (correct and complete). "
         'Reply with JSON only: {{"score": <0|1|2>}}')


def run_answers(rag: RAG, questions: list[dict]) -> list[dict]:
    proc = psutil.Process()
    judge_ok = rag.vision.available
    if not judge_ok:
        print("[judge] GEMINI_API_KEY not set -> skipping LLM-judge scores.")
    rows = []
    for q in questions:
        info = rag.answer(q["question"])
        row = {"id": q["id"], "type": q["type"], "refused": info["refused"],
               "refusal_correct": info["refused"] == (not answerable(q)),
               "citations_valid": not info["citations"]["invalid"] and not info["citations"]["uncited"],
               "latency_s": round(info["timings"]["total"], 2), "answer": info["answer"]}
        if judge_ok and answerable(q) and q.get("reference") and not info["refused"]:
            m = re.search(r'"score"\s*:\s*([0-2])',
                          rag.vision.text(JUDGE.format(q=q["question"], ref=q["reference"], a=info["answer"])))
            row["judge"] = int(m.group(1)) if m else None
        rows.append(row)
    rows.append({"id": "_summary", "rss_MB": round(proc.memory_info().rss / 1e6)})
    return rows


def run_variants(questions: list[dict], variants: list[dict]) -> list[dict]:
    """Build an index per variant and score retrieval. variant = {chunk_size, overlap, model, figures}."""
    from rag.embedder import Embedder
    from rag.pipeline import build_index
    from rag.retriever import Reranker
    from rag.store import Paths
    from rag.vision import Vision

    vision, reranker, embedders, rows = Vision(), Reranker(), {}, []
    for v in variants:
        emb = embedders.setdefault(v["model"], Embedder(v["model"]))
        tag = f"cs{v['chunk_size']}_ov{v['overlap']}_{v['model'].split('/')[-1]}_{'fig' if v['figures'] else 'nofig'}"
        paths = Paths.under(config.EXP_DIR / tag)
        t = time.time()
        build_index(config.PDF_DIR, paths, emb, v["chunk_size"], v["overlap"], v["figures"],
                    vision if v["figures"] else None, rebuild=True, log=lambda *_: None)
        build_s = time.time() - t
        rag = RAG(paths, v["model"], embedder=emb, reranker=reranker, vision=vision)
        res = [per_question(rag, q, "hybrid", True) for q in questions]
        fig = [r for r in res if r["type"] == "figure" and "R@5" in r]
        s = summarize(res)
        rows.append({"variant": tag, "chunks": len(rag.store.chunks), "build_s": round(build_s, 1),
                     "index_MB": round(paths.index.stat().st_size / 1e6, 2),
                     "P@5": s["P@5"], "R@5": s["R@5"], "MRR": s["MRR"],
                     "figure_R@5": round(mean(fig, "R@5"), 3) if fig else None,
                     "lat_p50_s": s["lat_p50_s"]})
    return rows


# ------------------------------------------------------------------ output ----
def md_table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def save(name: str, rows: list[dict]) -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / f"{name}.json").write_text(json.dumps(rows, indent=1, default=str), "utf-8")
    (config.RESULTS_DIR / f"{name}.md").write_text(md_table(rows), "utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="ablation", choices=["ablation", "gate", "answers", "grid", "figures"])
    ap.add_argument("--questions", default=str(config.TEST_QUESTIONS))
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=[400, 800, 1200])
    ap.add_argument("--overlaps", type=int, nargs="+", default=[0, 100, 200])
    ap.add_argument("--models", nargs="+", default=[config.EMBED_MODEL])
    a = ap.parse_args()
    qs = load_questions(a.questions)

    if a.mode == "grid":
        variants = [dict(chunk_size=c, overlap=o, model=m, figures=True)
                    for m in a.models for c in a.chunk_sizes for o in a.overlaps if o < c]
        rows = run_variants(qs, variants)
    elif a.mode == "figures":
        rows = run_variants(qs, [dict(chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP,
                                      model=config.EMBED_MODEL, figures=f) for f in (False, True)])
    else:
        rag = RAG()
        if not rag.store.chunks:
            raise SystemExit("Index is empty - run build_index.py first.")
        if a.mode == "ablation":
            rows = run_ablation(rag, qs)
            print(md_table(rows))
            print("\nBy question type (hybrid+rerank):")
            print(md_table(by_type(rag, qs)))
        elif a.mode == "gate":
            rows = gate_sweep(rag, qs)
        else:
            rows = run_answers(rag, qs)
    print("\n" + md_table(rows))
    save(a.mode, rows)
    print(f"\nSaved to results/{a.mode}.md / .json")


if __name__ == "__main__":
    main()
