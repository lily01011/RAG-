"""Vision API wrapper (Gemini REST) with an on-disk cache so re-indexing is free."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path

import requests

import config

PROMPT_VERSION = "v1"
DESCRIBE_PROMPT = (
    "You are reading a figure from a machine-learning / deep-learning document.\n"
    "Describe it so that someone who cannot see it could answer questions about it. Include: "
    "the figure type (architecture diagram, line chart, bar chart, table, etc.), every labelled "
    "component or axis, legends, units, concrete numbers or trends you can read, and the main "
    "takeaway. Be factual; do not guess unreadable values. Max 200 words.\n"
    "Caption from the document (may be empty): {caption}"
)
ASK_PROMPT = ("Look at this figure from an ML document and answer the question using only what "
              "is visible. If it is not answerable from the figure, say so.\nQuestion: {question}")


class Vision:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 cache_path: Path = config.VISION_CACHE, min_interval: float = config.VISION_MIN_INTERVAL):
        self.key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model or config.VISION_MODEL
        self.cache_path = Path(cache_path)
        self.min_interval = min_interval
        self._last = 0.0
        self._warned = False
        self.cache = {}
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text("utf-8"))
            except json.JSONDecodeError:
                self.cache = {}

    @property
    def available(self) -> bool:
        return bool(self.key)

    # -- low level -------------------------------------------------------------
    def _post(self, parts: list[dict]) -> str:
        if not self.available:
            if not self._warned:
                print("[vision] GEMINI_API_KEY not set -> figures will be indexed by caption only.")
                self._warned = True
            return ""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        for attempt in range(5):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            r = requests.post(url, headers={"x-goog-api-key": self.key},
                              json={"contents": [{"parts": parts}]}, timeout=120)
            if r.status_code in (429, 500, 503):
                time.sleep(3 * 2 ** attempt)
                continue
            r.raise_for_status()
            try:
                return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            except (KeyError, IndexError):      # blocked / empty response
                return ""
        return ""

    @staticmethod
    def _img_part(path) -> dict:
        data = base64.b64encode(Path(path).read_bytes()).decode()
        return {"inline_data": {"mime_type": "image/png", "data": data}}

    # -- public ----------------------------------------------------------------
    def describe(self, image_path, caption: str = "") -> str:
        key = hashlib.sha1(Path(image_path).read_bytes()).hexdigest() + ":" + PROMPT_VERSION
        if key in self.cache:
            return self.cache[key]
        text = self._post([{"text": DESCRIBE_PROMPT.format(caption=caption or "none")},
                           self._img_part(image_path)])
        if text:                                   # only cache successes
            self.cache[key] = text
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1), "utf-8")
        return text

    def ask_about(self, image_path, question: str) -> str:
        return self._post([{"text": ASK_PROMPT.format(question=question)}, self._img_part(image_path)])

    def text(self, prompt: str) -> str:
        """Plain text call (used by evaluate.py as LLM judge)."""
        return self._post([{"text": prompt}])
