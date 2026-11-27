"""Prompt construction, refusal text and citation validation."""
from __future__ import annotations

import re

REFUSAL = "I could not find this in the provided documents."

SYSTEM = (
    "You are a careful assistant answering questions about machine-learning and deep-learning "
    "documents. Use ONLY the numbered context blocks provided. Cite every claim with its block "
    "number like [1] or [2][3]. If the context does not contain the answer, reply exactly: "
    f"\"{REFUSAL}\" Do not use outside knowledge. Be concise."
)


def _pages(h: dict) -> str:
    a, b = h["page_start"], h["page_end"]
    return f"p.{a}" if a == b else f"pp.{a}-{b}"


def build_messages(question: str, hits: list[dict], count_tokens, budget: int = 2500):
    """Number context blocks, stop when the token budget is hit. Returns (messages, used_hits)."""
    blocks, used, total = [], [], 0
    for h in hits:
        kind = {"figure": "Figure", "table": "Table"}.get(h["type"], "Text")
        block = f"[{len(used) + 1}] ({h['source']}, {_pages(h)}, {kind})\n{h['text']}"
        n = count_tokens(block)
        if used and total + n > budget:
            break
        blocks.append(block)
        used.append(h)
        total += n
    user = ("Context:\n" + "\n\n".join(blocks) +
            f"\n\nQuestion: {question}\nAnswer (cite sources like [1]):")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], used


def is_refusal(text: str) -> bool:
    return "could not find this in the provided documents" in text.lower()


def validate_citations(answer: str, n_blocks: int) -> dict:
    cited = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    return {"valid": sorted({c for c in cited if 1 <= c <= n_blocks}),
            "invalid": sorted({c for c in cited if not 1 <= c <= n_blocks}),
            "uncited": not cited and not is_refusal(answer)}
