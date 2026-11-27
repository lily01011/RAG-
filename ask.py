"""Ask questions against the index.

    python ask.py "What is layer normalization?"
    python ask.py                       # interactive
    python ask.py "..." --deep-look --k 8 --profile colab
"""
import argparse

import config
from rag.engine import RAG


def show(info: dict):
    print("\n" + info["answer"])
    if info["refused"]:
        print(f"\n(no answer: best relevance {info['relevance']:.3f} < gate {info['threshold']:.3f} "
              f"on {info['gate_stage']} score)")
    print("\nSources:")
    for n, h in enumerate(info["hits"], 1):
        pages = h["page_start"] if h["page_start"] == h["page_end"] else f"{h['page_start']}-{h['page_end']}"
        extra = f"  [image: {h['image_path']}]" if h.get("image_path") else ""
        print(f"  [{n}] {h['source']} p.{pages} ({h['type']}, score {h['score']:.3f}){extra}")
    c = info["citations"]
    if c["invalid"] or c["uncited"]:
        print(f"\n! citation check: invalid={c['invalid']} uncited={c['uncited']}")
    print("\nTimings: " + ", ".join(f"{k} {v:.2f}s" for k, v in info["timings"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--no-hybrid", action="store_true", help="dense retrieval only")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--deep-look", action="store_true", help="send top figure image to the vision API")
    ap.add_argument("--gate", type=float, default=None, help="override relevance threshold")
    ap.add_argument("--profile", default=config.PROFILE, choices=list(config.PROFILES))
    a = ap.parse_args()

    rag = RAG(profile=a.profile)
    if not rag.store.chunks:
        raise SystemExit("Index is empty. Put PDFs in data/pdfs/ and run: python build_index.py")
    opts = dict(k=a.k, hybrid=not a.no_hybrid, rerank=not a.no_rerank, deep_look=a.deep_look, gate=a.gate)
    if a.question:
        show(rag.answer(a.question, **opts))
        return
    while True:
        try:
            q = input("\nQuestion (empty to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        show(rag.answer(q, **opts))


if __name__ == "__main__":
    main()
