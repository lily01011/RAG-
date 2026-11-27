"""RAG Lab - Gradio interface.   python app.py        (SHARE=1 python app.py  on Colab)

Tabs: Chat (streaming + cited sources + figure thumbnails) | Library (upload/index/remove PDFs)
      | Inspector (dense vs BM25 vs fused vs reranked) | Evaluation (ablation + gate sweep).
"""
import os
import shutil
from pathlib import Path

import gradio as gr
import pandas as pd

import config
import evaluate as ev
from rag.engine import RAG
from rag.pipeline import build_index
from rag.vision import Vision

rag = RAG()
config.PDF_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ helpers ---
def pages(h):
    return f"p.{h['page_start']}" if h["page_start"] == h["page_end"] else f"pp.{h['page_start']}-{h['page_end']}"


def sources_md(info):
    if not info["hits"]:
        return "_No passages retrieved._"
    head = ""
    if info["refused"]:
        head = (f"**No confident answer** - best relevance {info['relevance']:.3f} "
                f"< gate {info['threshold']:.3f}. Closest passages:\n\n")
    lines = []
    for n, h in enumerate(info["hits"], 1):
        icon = {"figure": "🖼", "table": "📊"}.get(h["type"], "📄")
        snippet = h["text"][:280].replace("\n", " ")
        lines.append(f"**{icon} [{n}] {h['source']} · {pages(h)}** (score {h['score']:.2f})  \n> {snippet}…")
    c = info["citations"]
    if c["invalid"] or c["uncited"]:
        lines.append(f"⚠️ citation check: invalid={c['invalid']} uncited={c['uncited']}")
    return head + "\n\n".join(lines)


def gallery_items(info):
    return [(str(config.ROOT / h["image_path"]), f"{h['source']} {pages(h)}")
            for h in info["hits"] if h.get("image_path") and (config.ROOT / h["image_path"]).exists()]


def timing_md(info):
    return "⏱ " + " · ".join(f"{k} {v:.2f}s" for k, v in info["timings"].items())


def docs_table():
    rows = [[n, m["pages"], m["chunks"], m["tables"], m["figures"]]
            for n, m in rag.store.meta.get("sources", {}).items()]
    return pd.DataFrame(rows, columns=["document", "pages", "chunks", "tables", "figures"])


def doc_names():
    return list(rag.store.meta.get("sources", {}))


# --------------------------------------------------------------------- chat ---
def chat(message, history, k, hybrid, use_rerank, deep, gate):
    if not message.strip():
        yield history, "", [], ""
        return
    if not rag.store.chunks:
        history = history + [{"role": "user", "content": message},
                             {"role": "assistant", "content": "The index is empty - add PDFs in the Library tab."}]
        yield history, "", [], ""
        return
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": ""}]
    opts = dict(k=int(k), hybrid=hybrid, rerank=use_rerank, deep_look=deep,
                gate=gate if use_rerank else None)
    for partial, info in rag.answer_stream(message, **opts):
        history[-1]["content"] = partial or "…"
        if info is None:
            yield history, gr.skip(), gr.skip(), gr.skip()
        else:
            yield history, sources_md(info), gallery_items(info), timing_md(info)


# ------------------------------------------------------------------ library ---
def index_files(files):
    log = []
    for f in files or []:
        shutil.copy(f, config.PDF_DIR / Path(f).name)
        log.append(f"uploaded {Path(f).name}")
    vision = Vision()
    build_index(config.PDF_DIR, rag.paths, rag.embedder, config.CHUNK_SIZE, config.CHUNK_OVERLAP,
                use_figures=True, vision=vision, log=log.append)
    rag.reload()
    return "\n".join(log), docs_table(), gr.Dropdown(choices=doc_names())


def remove_doc(name):
    if name:
        rag.store.remove_source(name)
        rag.store.save()
        pdf = config.PDF_DIR / name
        if pdf.exists():
            pdf.unlink()
        rag.reload()
    return docs_table(), gr.Dropdown(choices=doc_names(), value=None)


# ---------------------------------------------------------------- inspector ---
def inspect(query, k):
    if not query.strip() or not rag.store.chunks:
        empty = pd.DataFrame()
        return empty, empty, empty, empty, ""
    r = rag.retriever.search(query, k=int(k), mode="hybrid", rerank=True)

    def table(items):
        rows = []
        for rank, (i, s) in enumerate(items, 1):
            c = rag.store.chunks[i]
            rows.append([rank, c["source"], c["page_start"], c["type"], round(s, 4),
                         c["text"][:110].replace("\n", " ")])
        return pd.DataFrame(rows, columns=["rank", "source", "page", "type", "score", "snippet"])

    note = (f"relevance (top rerank prob) = **{r.relevance:.3f}** · gate = {config.GATE_RERANK} · "
            + ", ".join(f"{k} {v:.2f}s" for k, v in r.timings.items()))
    return (table(r.trace["dense"]), table(r.trace["bm25"]), table(r.trace["fused"]),
            table(r.trace.get("rerank", [])), note)


# --------------------------------------------------------------- evaluation ---
def run_ablation():
    if not config.TEST_QUESTIONS.exists():
        return pd.DataFrame([{"error": "data/test_questions.json not found"}])
    return pd.DataFrame(ev.run_ablation(rag, ev.load_questions()))


def run_gate():
    if not config.TEST_QUESTIONS.exists():
        return pd.DataFrame([{"error": "data/test_questions.json not found"}])
    return pd.DataFrame(ev.gate_sweep(rag, ev.load_questions()))


# ---------------------------------------------------------------------- UI ----
with gr.Blocks(title="RAG Lab") as demo:
    gr.Markdown("# RAG Lab for ML documents\nHybrid retrieval · cross-encoder rerank · figure-aware · cited answers")
    with gr.Tabs():
        with gr.Tab("Chat"):
            with gr.Row():
                with gr.Column(scale=3):
                    bot = gr.Chatbot(type="messages", height=470, label="Conversation")
                    box = gr.Textbox(placeholder="Ask about your documents and press Enter…", show_label=False)
                with gr.Column(scale=2):
                    src = gr.Markdown("Sources appear here.")
                    gal = gr.Gallery(label="Retrieved figures", columns=2, height=230)
                    tim = gr.Markdown()
            with gr.Accordion("Settings", open=False):
                k = gr.Slider(1, 10, value=config.TOP_K, step=1, label="Top-k")
                hyb = gr.Checkbox(True, label="Hybrid (BM25 + dense)")
                rr = gr.Checkbox(True, label="Cross-encoder rerank")
                deep = gr.Checkbox(False, label="Deep look: send top figure image to the vision API")
                gate = gr.Slider(0.0, 1.0, value=config.GATE_RERANK, step=0.005,
                                 label="Relevance gate (rerank probability; below this -> refuse)")
            box.submit(chat, [box, bot, k, hyb, rr, deep, gate], [bot, src, gal, tim]).then(
                lambda: "", None, box)

        with gr.Tab("Library"):
            up = gr.File(file_count="multiple", file_types=[".pdf"], label="Add PDFs")
            go = gr.Button("Index new / changed PDFs", variant="primary")
            log = gr.Textbox(label="Log", lines=7)
            tbl = gr.Dataframe(value=docs_table(), label="Indexed documents", interactive=False)
            with gr.Row():
                dd = gr.Dropdown(choices=doc_names(), label="Document")
                rm = gr.Button("Remove from index (and delete PDF)")
            go.click(index_files, up, [log, tbl, dd])
            rm.click(remove_doc, dd, [tbl, dd])

        with gr.Tab("Inspector"):
            gr.Markdown("See *why* passages were chosen: each retrieval stage side by side.")
            with gr.Row():
                iq = gr.Textbox(label="Query", scale=4)
                ik = gr.Slider(1, 10, value=5, step=1, label="Top-k", scale=1)
                ib = gr.Button("Inspect", variant="primary", scale=1)
            inote = gr.Markdown()
            with gr.Row():
                d1 = gr.Dataframe(label="Dense (cosine)")
                d2 = gr.Dataframe(label="BM25")
            with gr.Row():
                d3 = gr.Dataframe(label="Fused (RRF)")
                d4 = gr.Dataframe(label="Reranked (cross-encoder prob)")
            ib.click(inspect, [iq, ik], [d1, d2, d3, d4, inote])

        with gr.Tab("Evaluation"):
            gr.Markdown("Uses `data/test_questions.json`. For answer-quality and grid runs use `evaluate.py`.")
            with gr.Row():
                b1 = gr.Button("Retrieval ablation (dense / bm25 / hybrid / +rerank)")
                b2 = gr.Button("Refusal-gate sweep")
            e1 = gr.Dataframe(label="Ablation")
            e2 = gr.Dataframe(label="Gate sweep")
            b1.click(run_ablation, None, e1)
            b2.click(run_gate, None, e2)

if __name__ == "__main__":
    demo.queue().launch(share=os.getenv("SHARE") == "1", allowed_paths=[str(config.FIG_DIR)])
