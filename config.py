"""Central configuration. Override anything with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PDF_DIR = ROOT / "data" / "pdfs"
FIG_DIR = ROOT / "data" / "figures"
VISION_CACHE = ROOT / "data" / "vision_cache.json"
EXP_DIR = ROOT / "data" / "experiments"
RESULTS_DIR = ROOT / "results"
TEST_QUESTIONS = ROOT / "data" / "test_questions.json"

# Required deliverables live at the project root
INDEX_PATH = ROOT / "rag_index.faiss"
CHUNKS_PATH = ROOT / "chunks.json"
META_PATH = ROOT / "index_meta.json"

# ---- generator profiles: RAG_PROFILE=cpu (default) | colab -----------------
PROFILE = os.getenv("RAG_PROFILE", "cpu")
PROFILES = {
    "cpu":   {"model": "Qwen/Qwen2.5-1.5B-Instruct", "load_4bit": False, "max_new_tokens": 300},
    "colab": {"model": "Qwen/Qwen2.5-7B-Instruct",   "load_4bit": True,  "max_new_tokens": 400},
}

# ---- retrieval ---------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHUNK_SIZE = 800        # characters (MiniLM truncates at ~256 tokens ~ 1000 chars)
CHUNK_OVERLAP = 150
TOP_K = 5
CANDIDATES = 20         # candidates per retriever before fusion / rerank

# Refusal gate. Tune with:  python evaluate.py --mode gate
GATE_RERANK = 0.02      # on sigmoid(cross-encoder score)
GATE_DENSE = 0.25       # on cosine similarity (used when rerank is off)
CONTEXT_TOKEN_BUDGET = 2500

# ---- vision API (Gemini REST). Set GEMINI_API_KEY. ----------------------------
VISION_MODEL = os.getenv("VISION_MODEL", "gemini-2.5-flash")  # use any current free-tier model
VISION_MIN_INTERVAL = float(os.getenv("VISION_MIN_INTERVAL", "4.5"))  # seconds between calls
