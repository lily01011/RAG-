"""Read PDFs -> clean -> chunk -> embed -> FAISS index (+ chunks.json).

    python build_index.py                      # incremental: only new/changed PDFs
    python build_index.py --rebuild            # from scratch
    python build_index.py --chunk-size 400 --overlap 100 --no-figures
"""
import argparse

import config
from rag.embedder import Embedder
from rag.pipeline import build_index
from rag.store import Paths
from rag.vision import Vision


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir", default=str(config.PDF_DIR))
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    ap.add_argument("--embed-model", default=config.EMBED_MODEL)
    ap.add_argument("--no-figures", action="store_true", help="skip figure extraction / vision API")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    vision = None if a.no_figures else Vision()
    build_index(a.pdf_dir, Paths(), Embedder(a.embed_model), a.chunk_size, a.overlap,
                use_figures=not a.no_figures, vision=vision, rebuild=a.rebuild)


if __name__ == "__main__":
    main()
