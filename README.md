# RAG Lab - figure-aware RAG for ML/DL documents

```
PDFs -> PyMuPDF (clean text, sections, tables, figure crops)
     -> vision API describes each figure -> text chunk (+ caption + "mentioned in text")
     -> Sentence-Transformers -> FAISS (+ BM25)      => rag_index.faiss + chunks.json
Question -> dense + BM25 -> RRF fusion -> cross-encoder rerank -> relevance gate
         -> prompt with numbered context -> Hugging Face LM -> answer + validated [n] citations
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GEMINI_API_KEY=...        # optional: figure descriptions; without it figures use captions only
export VISION_MODEL=...          # optional: any current free-tier vision model (default in config.py)
```

## Use
```bash
# 1. put PDFs in data/pdfs/
python build_index.py                       # incremental; --rebuild, --chunk-size, --overlap, --no-figures
python ask.py "Why does the paper use layer norm?"      # or run without args for interactive mode
python app.py                               # Gradio UI at http://127.0.0.1:7860
python -m pytest -q                         # unit tests (no model downloads)
```

## Evaluate (fill `data/test_questions.json` first - ~40 questions, see the template)
```bash
python evaluate.py --mode ablation   # dense / bm25 / hybrid / hybrid+rerank, P@k R@k MRR, latency
python evaluate.py --mode gate       # pick the refusal threshold, then set GATE_RERANK in config.py
python evaluate.py --mode answers    # refusal accuracy, citation validity, latency, memory, LLM judge
python evaluate.py --mode grid --models sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5
python evaluate.py --mode figures    # figure chunks on vs off
```
Results are written to `results/`.

## Google Colab (free GPU for the generator)
```python
!git clone <your repo> && cd <repo> && pip install -r requirements.txt bitsandbytes
import os; os.environ["RAG_PROFILE"]="colab"; os.environ["GEMINI_API_KEY"]="..."; os.environ["SHARE"]="1"
!python build_index.py && python app.py        # prints a public gradio.live link
```

## Known limitations (put these in your report)
- Two-column layouts rely on PDF block order; figure detection for vector graphics is heuristic.
- `find_tables` only detects ruled tables; equations are extracted as plain text.
- all-MiniLM-L6-v2 truncates input at ~256 tokens, so chunk sizes >1000 chars lose text (the grid shows this).
- The vision model can misread charts - answers always cite the page and keep the figure crop for verification.
