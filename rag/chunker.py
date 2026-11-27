"""Section-aware sliding-window chunking + table/figure chunk builders."""
from __future__ import annotations

import itertools
import re

from rag.parser import CAPTION_RE

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(\"\u201c])")


def safe_stem(source: str) -> str:
    return re.sub(r"[^\w\-]+", "_", source.rsplit(".", 1)[0])


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_RE.split(text) if s.strip()]


def windows(units: list[tuple[int, str]], size: int, overlap: int):
    """Yield lists of (page, sentence) of ~`size` chars; consecutive windows share ~`overlap` chars."""
    i = 0
    while i < len(units):
        j, n = i, 0
        while j < len(units) and (n == 0 or n + len(units[j][1]) + 1 <= size):
            n += len(units[j][1]) + 1
            j += 1
        yield units[i:j]
        if j >= len(units):
            break
        k, o = j, 0
        while k > i + 1 and o + len(units[k - 1][1]) <= overlap:
            o += len(units[k - 1][1]) + 1
            k -= 1
        i = k


def chunk_paragraphs(paragraphs: list[dict], source: str, size=800, overlap=150) -> list[dict]:
    """Chunks never cross a section boundary; page_start/page_end track the pages used."""
    stem, chunks = safe_stem(source), []
    for section, group in itertools.groupby(paragraphs, key=lambda p: p["section"]):
        units = [(p["page"], s) for p in group for s in split_sentences(p["text"])]
        for w in windows(units, size, overlap):
            text = " ".join(u[1] for u in w)
            if len(text) < 40:
                continue
            pages = [u[0] for u in w]
            chunks.append({"id": f"{stem}_c{len(chunks)}", "type": "text", "source": source,
                           "page_start": min(pages), "page_end": max(pages),
                           "section": section, "text": text})
    return chunks


def table_chunks(tables: list[dict], source: str, max_chars=1500) -> list[dict]:
    stem, out = safe_stem(source), []
    for ti, t in enumerate(tables):
        lines = t["text"].split("\n")
        head, rows = lines[:2], lines[2:]
        pieces, cur = [], list(head)
        n = sum(len(x) + 1 for x in cur)
        for r in rows:
            if n + len(r) > max_chars and len(cur) > len(head):
                pieces.append("\n".join(cur))
                cur, n = list(head), sum(len(x) + 1 for x in head)
            cur.append(r)
            n += len(r) + 1
        pieces.append("\n".join(cur))
        for j, piece in enumerate(pieces):
            out.append({"id": f"{stem}_t{ti}_{j}", "type": "table", "source": source,
                        "page_start": t["page"], "page_end": t["page"],
                        "section": t["section"], "text": "Table:\n" + piece})
    return out


def referring_sentences(number, paragraphs: list[dict], max_n=2) -> list[str]:
    """Sentences elsewhere in the paper that mention 'Figure N' (adds retrieval vocabulary)."""
    if number is None:
        return []
    pat = re.compile(rf"\b(?:Figure|Fig\.?)\s*{number}\b(?!\d)", re.I)
    out = []
    for p in paragraphs:
        m = CAPTION_RE.match(p["text"])
        if m and int(m.group(2)) == number:
            continue
        for s in split_sentences(p["text"]):
            if pat.search(s):
                out.append(s)
                if len(out) >= max_n:
                    return out
    return out


def figure_chunk(fig: dict, description: str, paragraphs: list[dict], source: str, idx: int):
    label = fig["label"] or "Figure (unlabeled)"
    parts = [f"{label}. {fig['caption']}".strip()]
    if description:
        parts.append("Visual description: " + description)
    refs = referring_sentences(fig["number"], paragraphs)
    if refs:
        parts.append("Mentioned in text: " + " ".join(refs))
    if not fig["caption"] and not description:
        return None  # nothing searchable
    return {"id": f"{safe_stem(source)}_fig{idx}", "type": "figure", "source": source,
            "page_start": fig["page"], "page_end": fig["page"], "section": fig["section"],
            "text": "\n".join(parts), "image_path": fig["image_path"]}
