"""Fast tests that need no model downloads:  python -m pytest -q"""
import pymupdf as fitz
import numpy as np

from rag.chunker import chunk_paragraphs, figure_chunk, table_chunks, windows
from rag.parser import parse_pdf
from rag.prompts import REFUSAL, build_messages, validate_citations
from rag.retriever import rrf
from rag.store import Paths, Store


def test_windows_overlap_and_progress():
    units = [(1, f"Sentence number {i} is here.") for i in range(30)]
    ws = list(windows(units, size=120, overlap=40))
    assert sum(len(w) for w in ws) >= 30
    assert set(units[:1]) <= set(ws[0]) and ws[-1][-1] == units[-1]
    assert set(ws[0]) & set(ws[1])                      # consecutive windows overlap


def test_chunks_respect_sections_and_pages():
    paras = [{"page": 1, "section": "A", "text": "Alpha text goes here. " * 20},
             {"page": 2, "section": "A", "text": "More alpha on page two. " * 20},
             {"page": 3, "section": "B", "text": "Beta text lives in another section. " * 5}]
    ch = chunk_paragraphs(paras, "doc.pdf", size=300, overlap=50)
    assert all(c["section"] in ("A", "B") for c in ch)
    assert {c["section"] for c in ch} == {"A", "B"}
    assert any(c["page_start"] != c["page_end"] for c in ch) or max(c["page_end"] for c in ch) == 3


def test_table_chunks_repeat_header():
    md = "| a | b |\n|---|---|\n" + "\n".join(f"| {i} | {i*2} |" for i in range(400))
    out = table_chunks([{"page": 4, "section": "S", "text": md}], "d.pdf", max_chars=500)
    assert len(out) > 1 and all("| a | b |" in c["text"] for c in out)


def test_rrf_prefers_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] in (1, 3) and {i for i, _ in fused} == {1, 2, 3, 4}


def test_citations():
    assert validate_citations("A [1] and B [3][7]", 3) == {"valid": [1, 3], "invalid": [7], "uncited": False}
    assert validate_citations("no cites", 3)["uncited"] is True
    assert validate_citations(REFUSAL, 3)["uncited"] is False


def test_prompt_budget():
    hits = [{"type": "text", "source": "d.pdf", "page_start": 1, "page_end": 1, "text": "x " * 50}] * 5
    msgs, used = build_messages("q?", hits, lambda t: len(t.split()), budget=250)
    assert 1 <= len(used) < 5 and "[1]" in msgs[1]["content"]


def test_store_add_remove_roundtrip(tmp_path):
    p = Paths.under(tmp_path)
    s = Store(p)
    rng = np.random.default_rng(0)
    v = rng.normal(size=(6, 8)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    chunks = [{"id": str(i), "type": "text", "source": "a.pdf" if i < 3 else "b.pdf",
               "page_start": 1, "page_end": 1, "section": "", "text": f"layer norm text {i}"} for i in range(6)]
    s.add(chunks, v)
    s.meta["sources"] = {"a.pdf": {}, "b.pdf": {}}
    s.save()
    s2 = Store.load(p)
    assert s2.index.ntotal == 6 and s2.dense_search(v[:1], 1)[0][0] == 0
    assert s2.bm25_search("layer norm", 3)
    s2.remove_source("a.pdf")
    assert s2.index.ntotal == 3 and all(c["source"] == "b.pdf" for c in s2.chunks)
    assert s2.dense_search(v[3:4], 1)[0][0] == 0


def _make_pdf(path):
    doc = fitz.open()
    for pno in range(2):
        page = doc.new_page()
        page.insert_text((72, 80), "1 Introduction" if pno == 0 else "2 Results", fontsize=16)
        page.insert_textbox(fitz.Rect(72, 100, 520, 220),
                            "Batch normalization stabilises training of deep networks. "
                            "It normalises activations per mini-batch. As shown in Figure 1 accuracy improves. " * 2,
                            fontsize=10)
        if pno == 1:
            for i in range(8):
                page.draw_rect(fitz.Rect(100 + i * 40, 300, 120 + i * 40, 330 + i * 12), fill=(0.4, 0.4, 0.9))
            page.insert_text((100, 450), "Figure 1: Accuracy of each model variant.", fontsize=9)
    doc.save(str(path))


def test_parser_finds_sections_and_vector_figure(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _make_pdf(pdf)
    doc = parse_pdf(pdf, fig_dir=tmp_path / "figs")
    secs = {p["section"] for p in doc["paragraphs"]}
    assert "1 Introduction" in secs and "2 Results" in secs
    assert len(doc["figures"]) == 1
    f = doc["figures"][0]
    assert f["label"] == "Figure 1" and f["page"] == 2 and "Accuracy" in f["caption"]
    c = figure_chunk({**f}, "Bar chart of 8 bars.", doc["paragraphs"], "paper.pdf", 0)
    assert "Bar chart" in c["text"] and "Mentioned in text" in c["text"] and c["type"] == "figure"
