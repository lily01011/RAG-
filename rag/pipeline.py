"""Incremental index building (shared by build_index.py, app.py and evaluate.py)."""
from __future__ import annotations

from pathlib import Path

import config
from rag.chunker import chunk_paragraphs, figure_chunk, table_chunks
from rag.parser import file_hash, parse_pdf
from rag.store import Paths, Store, embed_text


def build_index(pdf_dir, paths: Paths, embedder, chunk_size=config.CHUNK_SIZE,
                overlap=config.CHUNK_OVERLAP, use_figures=True, vision=None,
                rebuild=False, log=print) -> Store:
    """Index every PDF in `pdf_dir`. Unchanged PDFs are skipped; changed/removed ones are replaced."""
    store = Store(paths) if rebuild else Store.load(paths)
    meta = store.meta
    params = {"embed_model": embedder.name, "dim": embedder.dim, "chunk_size": chunk_size,
              "overlap": overlap, "use_figures": use_figures}
    if store.chunks and any(meta.get(k) != v for k, v in params.items()):
        log("Index parameters changed -> rebuilding from scratch.")
        store = Store(paths)
        meta = store.meta
    meta.update(params)

    pdfs = sorted(Path(pdf_dir).glob("*.pdf"))
    for gone in set(meta["sources"]) - {p.name for p in pdfs}:
        log(f"Removing deleted document: {gone}")
        store.remove_source(gone)

    for pdf in pdfs:
        h = file_hash(pdf)
        if meta["sources"].get(pdf.name, {}).get("hash") == h:
            log(f"= {pdf.name}: unchanged, skipped")
            continue
        store.remove_source(pdf.name)
        log(f"+ {pdf.name}: parsing...")
        doc = parse_pdf(pdf, extract_figures=use_figures)
        chunks = chunk_paragraphs(doc["paragraphs"], pdf.name, chunk_size, overlap)
        chunks += table_chunks(doc["tables"], pdf.name)
        n_fig = 0
        for i, fig in enumerate(doc["figures"]):
            desc = ""
            if vision is not None:
                desc = vision.describe(config.ROOT / fig["image_path"], fig["caption"])
            c = figure_chunk(fig, desc, doc["paragraphs"], pdf.name, i)
            if c:
                chunks.append(c)
                n_fig += 1
        log(f"  {doc['n_pages']} pages -> {len(chunks)} chunks "
            f"({len(doc['tables'])} tables, {n_fig} figures)")
        vecs = embedder.encode([embed_text(c) for c in chunks], show_progress=True)
        store.add(chunks, vecs)
        meta["sources"][pdf.name] = {"hash": h, "pages": doc["n_pages"], "chunks": len(chunks),
                                     "tables": len(doc["tables"]), "figures": n_fig}
    store.save()
    log(f"Index saved: {len(store.chunks)} chunks from {len(meta['sources'])} documents.")
    return store
