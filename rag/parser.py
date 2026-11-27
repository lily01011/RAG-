"""PDF -> clean paragraphs (with section + page), markdown tables, figure crops.

Uses PyMuPDF only. Figures are found two ways because ML papers contain both:
  * raster images           -> page.get_image_info()
  * vector graphics/charts  -> clusters of page.get_drawings() (diagrams, matplotlib plots)
and paired with their "Figure N: ..." caption when one is nearby.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

import config

LIGATURES = str.maketrans({"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",
                           "\ufb03": "ffi", "\ufb04": "ffl", "\u00ad": ""})
CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.?)\s*(\d+)\s*[:.\-\u2013]\s*", re.I)
PAGE_NUM_RE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?\s*$", re.I)
REF_HEAD_RE = re.compile(r"^(\d+\.?\s*)?(references|bibliography)\s*$", re.I)


def file_hash(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------- text blocks
def _join_lines(lines: list[str]) -> str:
    out = ""
    for ln in filter(None, lines):
        if out.endswith("-") and ln[:1].islower():      # de-hyphenate line breaks
            out = out[:-1] + ln
        else:
            out = f"{out} {ln}" if out else ln
    return re.sub(r"\s+", " ", out).strip()


def _block_info(block: dict):
    spans = [s for ln in block.get("lines", []) for s in ln["spans"] if s["text"].strip()]
    if not spans:
        return None
    n = sum(len(s["text"]) for s in spans)
    size = sum(s["size"] * len(s["text"]) for s in spans) / n
    bold = sum(len(s["text"]) for s in spans
               if (s["flags"] & 16) or "bold" in s["font"].lower()) / n > 0.6
    lines = ["".join(s["text"] for s in ln["spans"]).translate(LIGATURES).strip()
             for ln in block["lines"]]
    text = _join_lines(lines)
    if not text:
        return None
    return {"text": text, "size": size, "bold": bold,
            "rect": fitz.Rect(block["bbox"]), "n_lines": len(lines)}


def _is_heading(b: dict, body: float) -> bool:
    t = b["text"]
    if len(t) > 100 or b["n_lines"] > 2 or CAPTION_RE.match(t):
        return False
    if sum(c.isalpha() for c in t) < 0.5 * len(t):
        return False
    big = b["size"] >= body * 1.12
    bold_short = b["bold"] and len(t) < 80 and not t.endswith((".", ",", ";", ":"))
    return big or bold_short


def _overlap_ratio(a: fitz.Rect, b: fitz.Rect) -> float:
    """Fraction of rect `a` covered by rect `b`."""
    x0, y0, x1, y1 = max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)
    area = (a.x1 - a.x0) * (a.y1 - a.y0)
    if x1 <= x0 or y1 <= y0 or area <= 0:
        return 0.0
    return ((x1 - x0) * (y1 - y0)) / area


def _center_in(inner: fitz.Rect, outer: fitz.Rect) -> bool:
    cx, cy = (inner.x0 + inner.x1) / 2, (inner.y0 + inner.y1) / 2
    return outer.x0 <= cx <= outer.x1 and outer.y0 <= cy <= outer.y1


# ---------------------------------------------------------------------- tables
def _to_markdown(rows: list[list]) -> str:
    rows = [[re.sub(r"\s+", " ", (c or "")).strip() for c in r] for r in rows]
    w = max(len(r) for r in rows)
    rows = [r + [""] * (w - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _find_tables(page) -> list[tuple[fitz.Rect, str]]:
    out = []
    try:
        for t in page.find_tables().tables:
            rows = t.extract()
            if rows and len(rows) >= 2 and len(rows[0]) >= 2:
                out.append((fitz.Rect(t.bbox), _to_markdown(rows)))
    except Exception:  # find_tables is heuristic; never let it break indexing
        pass
    return out


# --------------------------------------------------------------------- figures
def _merge(boxes: list[list[float]], gap: float) -> list[list[float]]:
    """Greedy union of boxes [x0,y0,x1,y1,n] that are closer than `gap`."""
    out: list[list[float]] = []
    for b in boxes:
        b = list(b)
        merged = True
        while merged:
            merged = False
            for o in out:
                if not (b[2] + gap < o[0] or o[2] + gap < b[0] or
                        b[3] + gap < o[1] or o[3] + gap < b[1]):
                    b = [min(b[0], o[0]), min(b[1], o[1]),
                         max(b[2], o[2]), max(b[3], o[3]), b[4] + o[4]]
                    out.remove(o)
                    merged = True
                    break
        out.append(b)
    return out


def _figure_boxes(page, table_rects) -> list[fitz.Rect]:
    pr = page.rect
    page_area = pr.width * pr.height
    boxes = []
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"])
        if r.width >= 60 and r.height >= 60:
            boxes.append([r.x0, r.y0, r.x1, r.y1, 10])
    seen = set()
    for d in page.get_drawings():
        r = d["rect"]
        if r.width * r.height > 0.8 * page_area:      # page borders / backgrounds
            continue
        key = (round(r.x0), round(r.y0), round(r.x1), round(r.y1))
        if key in seen:
            continue
        seen.add(key)
        boxes.append([r.x0 - 1, r.y0 - 1, r.x1 + 1, r.y1 + 1, 1])
    out = []
    for x0, y0, x1, y1, n in _merge(boxes, 12):
        w, h = x1 - x0, y1 - y0
        if n < 6 or w < 100 or h < 80 or w * h > 0.9 * page_area:
            continue
        rect = fitz.Rect(x0, y0, x1, y1)
        if any(_overlap_ratio(rect, t) > 0.5 for t in table_rects):
            continue
        out.append(rect)
    return out


def _assign_captions(regions: list[fitz.Rect], blocks: list[dict], page_rect: fitz.Rect) -> list[dict]:
    caps = [b for b in blocks if CAPTION_RE.match(b["text"])]
    used: set[int] = set()
    figs = []
    for r in regions:
        best, best_d = None, 1e9
        for ci, c in enumerate(caps):
            cr = c["rect"]
            if ci in used or cr.x1 < r.x0 or cr.x0 > r.x1:
                continue
            if cr.y0 >= r.y1 - 5:
                d = cr.y0 - r.y1
            elif cr.y1 <= r.y0 + 5:
                d = r.y0 - cr.y1
            else:
                continue
            if d <= 80 and d < best_d:
                best, best_d = ci, d
        fig = {"region": r, "crop": fitz.Rect(r), "caption": "", "label": "", "number": None,
               "full_page": False}
        if best is not None:
            used.add(best)
            c = caps[best]
            m = CAPTION_RE.match(c["text"])
            fig.update(caption=c["text"], number=int(m.group(2)), label=f"Figure {m.group(2)}")
            fig["crop"].include_rect(c["rect"])
        figs.append(fig)
    if not regions:  # fallback: caption but no detectable graphic -> render the whole page
        for ci, c in enumerate(caps):
            m = CAPTION_RE.match(c["text"])
            figs.append({"region": None, "crop": fitz.Rect(page_rect), "caption": c["text"],
                         "number": int(m.group(2)), "label": f"Figure {m.group(2)}", "full_page": True})
    return figs


def _render(page, rect: fitz.Rect, out_path: Path, dpi: int) -> None:
    clip = fitz.Rect(rect.x0 - 4, rect.y0 - 4, rect.x1 + 4, rect.y1 + 4)
    clip.intersect(page.rect)
    page.get_pixmap(clip=clip, dpi=dpi).save(str(out_path))


# ------------------------------------------------------------------ main entry
def parse_pdf(path, fig_dir=None, extract_figures=True, dpi=150, skip_references=True) -> dict:
    """Returns {source, hash, n_pages, paragraphs, tables, figures}."""
    path = Path(path)
    stem = re.sub(r"[^\w\-]+", "_", path.stem)
    fig_dir = Path(fig_dir or config.FIG_DIR)
    if extract_figures:
        fig_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(path))
    pages = []
    for pno, page in enumerate(doc, start=1):                       # pass 1: raw material
        tables = _find_tables(page)
        trects = [t[0] for t in tables]
        raw = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]
        blocks = [b for b in (_block_info(x) for x in raw if x.get("type") == 0)
                  if b and not any(_overlap_ratio(b["rect"], t) > 0.5 for t in trects)]
        regions = _figure_boxes(page, trects)
        figs = _assign_captions(regions, blocks, page.rect)
        blocks = [b for b in blocks if not any(_center_in(b["rect"], r) for r in regions)]
        saved = []
        if extract_figures:
            for i, f in enumerate(figs):
                name = f"{stem}_p{pno}_full.png" if f["full_page"] else f"{stem}_p{pno}_f{i}.png"
                out = fig_dir / name
                if not out.exists():
                    _render(page, f["crop"], out, dpi)
                saved.append({"page": pno, "label": f["label"], "number": f["number"],
                              "caption": f["caption"],
                              "image_path": Path(os.path.relpath(out, config.ROOT)).as_posix()})
        pages.append({"no": pno, "h": page.rect.height, "blocks": blocks,
                      "tables": tables, "figures": saved})

    n = len(pages)
    sizes: Counter = Counter()
    for p in pages:
        for b in p["blocks"]:
            sizes[round(b["size"])] += len(b["text"])
    body = max(sizes, key=sizes.get) if sizes else 10

    def in_margin(b, h):
        return b["rect"].y1 < 0.08 * h or b["rect"].y0 > 0.92 * h

    def norm(t):
        return re.sub(r"\d+", "#", t.lower()).strip()

    margin_keys: Counter = Counter()
    for p in pages:
        margin_keys.update({norm(b["text"]) for b in p["blocks"] if in_margin(b, p["h"])})
    repeated = {k for k, c in margin_keys.items() if n >= 4 and c >= max(3, 0.3 * n)}

    paragraphs, tables_out, figures_out = [], [], []
    section, in_refs = "", False
    for p in pages:                                                  # pass 2: sections
        for b in p["blocks"]:
            t = b["text"]
            if in_margin(b, p["h"]) and (norm(t) in repeated or PAGE_NUM_RE.match(t)):
                continue
            if _is_heading(b, body):
                section, in_refs = t, bool(REF_HEAD_RE.match(t))
                continue
            if (in_refs and skip_references) or len(t) < 20:
                continue
            paragraphs.append({"page": p["no"], "section": section, "text": t})
        for _, md in p["tables"]:
            tables_out.append({"page": p["no"], "section": section, "text": md})
        for f in p["figures"]:
            figures_out.append({**f, "section": section})
    doc.close()
    return {"source": path.name, "hash": file_hash(path), "n_pages": n,
            "paragraphs": paragraphs, "tables": tables_out, "figures": figures_out}
