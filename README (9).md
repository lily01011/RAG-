# RAG Lab — Figure-Aware Retrieval-Augmented Generation for PDF Documents

A PDF question-answering system designed for technical and educational documents, especially Machine Learning and Deep Learning material. It retrieves information from document text, tables, charts, and diagrams, then generates answers grounded in the indexed PDFs.

Unlike a basic text-only RAG pipeline, this project also detects figures in PDFs and can use a vision model to describe their contents. These descriptions are indexed alongside the document text so that users can ask questions about diagrams and charts.

> **Important:** Figure understanding depends on figure detection and, for detailed visual descriptions, an optional Gemini Vision API key. Without the key, the system can still index figure captions and related text, but it cannot generate full visual descriptions.

---

## Project authors

**Developed by:**
- **Miloudy Meroua Mmria**
- **Rouabhi Ranya**

**Academic level:** 5th-year State Engineering students in Artificial Intelligence  
**Project:** Figure-aware Retrieval-Augmented Generation (RAG) system

---

## Main capabilities

| Capability | Description |
|---|---|
| PDF ingestion | Index multiple PDF documents from `data/pdfs/`. |
| Text extraction | Extracts and cleans PDF text using PyMuPDF. |
| Section-aware chunking | Splits content into overlapping chunks while retaining source and page information. |
| Table extraction | Detects supported tables and stores their content as Markdown-like text chunks. |
| Figure and diagram detection | Detects figure regions, including raster images and some vector-based graphics, and saves crops. |
| Figure descriptions | Optionally sends detected figures to a Gemini vision model to describe diagrams, charts, labels, components, and visible trends. |
| Semantic retrieval | Uses Sentence Transformers embeddings and FAISS for dense vector search. |
| Keyword retrieval | Uses BM25 to retrieve passages using lexical matching. |
| Hybrid retrieval | Combines dense and BM25 results using Reciprocal Rank Fusion (RRF). |
| Reranking | Uses a cross-encoder to reorder retrieved passages. |
| Relevance gate | Can refuse to answer when retrieved evidence is not relevant enough. |
| Source citations | Returns references to the source PDF and page(s), with numbered citations in the answer. |
| Local language model | Uses a Hugging Face instruction model to generate answers locally. |
| Web interface | Provides a Gradio interface for chatting with documents and inspecting retrieval. |
| Evaluation tools | Includes scripts for retrieval evaluation, refusal-gate tuning, answer checks, and figure-related comparisons. |

## How it works

### 1. PDF indexing

```mermaid
flowchart TD
    A[PDF documents] --> B[PyMuPDF extraction]
    B --> C[Clean text and detect sections]
    A --> D[Table detection]
    A --> E[Figure and diagram detection]
    E --> F[Crop detected figures]
    F --> G{Gemini Vision API configured?}
    G -->|Yes| H[Generate figure descriptions]
    G -->|No| I[Use captions and nearby text]
    C --> J[Section-aware chunking]
    D --> K[Table chunks]
    H --> L[Figure chunks]
    I --> L
    J --> M[Sentence Transformer embeddings]
    K --> M
    L --> M
    M --> N[FAISS vector index]
    J --> O[Chunk metadata and source pages]
    K --> O
    L --> O
```

### 2. Question answering

```mermaid
flowchart TD
    A[User question] --> B[Question embedding]
    B --> C[FAISS dense retrieval]
    A --> D[BM25 keyword retrieval]
    C --> E[Reciprocal Rank Fusion]
    D --> E
    E --> F[Cross-encoder reranking]
    F --> G{Relevant evidence found?}
    G -->|No| H[Return a refusal / not found response]
    G -->|Yes| I[Build prompt with retrieved context]
    I --> J[Local Hugging Face language model]
    J --> K[Check citations]
    K --> L[Answer with source references]
```

### 3. How diagrams and charts are handled

The PDF parser attempts to identify figure regions, including raster images and groups of vector drawings. It crops detected regions and associates them with nearby captions and relevant surrounding text.

When a Gemini Vision API key is configured, the system can request a textual description of each detected figure during indexing. The description is stored as searchable content together with the figure caption and related document text. This allows the retrieval system to find relevant diagram or chart information when a user asks a question.

The system can also support a deeper visual inspection during question answering (`--deep-look`), where the original figure crop can be sent to the vision model.

**Figure understanding has limitations:** detection is heuristic, some diagrams may be missed or cropped imperfectly, and vision-generated descriptions may contain mistakes. Check the cited PDF page and displayed figure crop when visual details matter.

---

## Technology stack

- **Python**
- **PyMuPDF** — PDF text extraction, tables, and figure detection/cropping
- **Sentence Transformers** — text embeddings
- **FAISS** — vector similarity search
- **rank-bm25** — keyword retrieval
- **Cross-encoder** — reranking
- **Hugging Face Transformers / PyTorch** — local answer generation
- **Gemini Vision API (optional)** — figure and diagram descriptions
- **Gradio** — web interface
- **Pandas** — evaluation and interface data handling

---

## Project structure

```text
rag-lab/
├── app.py                  # Gradio web application
├── ask.py                  # Command-line question answering
├── build_index.py          # Build or update the document index
├── evaluate.py             # Evaluation and experiment modes
├── config.py               # Model, retrieval, and path configuration
├── requirements.txt        # Python dependencies
├── rag/
│   ├── parser.py            # PDF text, table, and figure extraction
│   ├── chunker.py           # Text, table, and figure chunking
│   ├── vision.py            # Gemini Vision API client and cache
│   ├── embedder.py          # Sentence Transformers wrapper
│   ├── store.py              # FAISS/BM25 storage and persistence
│   ├── retriever.py          # Dense, BM25, fusion, and reranking
│   ├── generator.py          # Local Hugging Face generation
│   ├── prompts.py            # Prompts, refusal text, citation validation
│   ├── pipeline.py           # PDF indexing pipeline
│   └── engine.py             # RAG question-answering orchestration
├── data/
│   ├── pdfs/                 # Place PDF documents here
│   └── test_questions.json   # Evaluation questions
└── tests/
    └── test_core.py          # Core tests
```

Files such as `rag_index.faiss`, `chunks.json`, `index_meta.json`, extracted figure crops, and the vision cache are generated during indexing.

---

## Requirements

- Python 3.10 or newer
- Internet access for the initial download of Python packages and pretrained models
- Around 8 GB RAM is recommended for the default CPU profile
- Additional disk space for downloaded language and embedding models
- A Gemini API key is optional and is used for detailed figure descriptions

The default profile uses a local Qwen2.5 1.5B instruction model for generation. A Colab profile is also provided for a larger 7B model with 4-bit loading.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/rag-lab.git
cd rag-lab
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt (CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure optional Gemini Vision access

A Gemini API key enables detailed descriptions of detected figures. It is not required for text-based PDF indexing and question answering.

**Windows PowerShell:**
```powershell
$env:GEMINI_API_KEY = "YOUR_API_KEY"
```

**Windows CMD:**
```cmd
set GEMINI_API_KEY=YOUR_API_KEY
```

**Linux / macOS:**
```bash
export GEMINI_API_KEY="YOUR_API_KEY"
```

The optional model setting can be configured with `VISION_MODEL`. The configured model must be available to the API key and supported by the Gemini API.

Never hard-code an API key in source files or commit it to GitHub.

---

## How to use

### 1. Add PDF documents

Place the PDF files you want to query inside:

```text
data/pdfs/
```

The system is intended for technical PDFs that may contain text, tables, charts, and diagrams.

### 2. Build the index

```bash
python build_index.py
```

The indexing process extracts document content, creates chunks, generates embeddings, and saves the retrieval index.

Useful options:

```bash
python build_index.py --rebuild
python build_index.py --no-figures
python build_index.py --chunk-size 400 --overlap 100
python build_index.py --embed-model BAAI/bge-small-en-v1.5
```

- `--rebuild`: rebuild the index from scratch.
- `--no-figures`: skip figure extraction and figure processing.
- `--chunk-size`: set the chunk size.
- `--overlap`: set the overlap between chunks.
- `--embed-model`: choose the embedding model.

The pipeline supports incremental indexing: unchanged PDFs can be skipped when the index settings remain the same.

### 3. Ask questions from the terminal

```bash
python ask.py "What is backpropagation?"
```

Start interactive question-answering mode:

```bash
python ask.py
```

Ask about a figure and request a deeper visual inspection:

```bash
python ask.py "What does the architecture diagram show?" --deep-look --k 8
```

Answers are based on retrieved document passages and include source information such as the PDF filename and page.

### 4. Launch the web application

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:7860
```

The Gradio application includes:

- **Chat:** ask questions and inspect cited passages and figure thumbnails.
- **Library:** upload, index, and manage PDF documents.
- **Inspector:** compare dense, BM25, fused, and reranked retrieval results.
- **Evaluation:** run supported evaluation and retrieval experiments.

### 5. Run tests

```bash
python -m pytest -q
```

---

## Evaluation

The project includes evaluation modes in `evaluate.py`:

```bash
python evaluate.py --mode ablation
python evaluate.py --mode gate
python evaluate.py --mode answers
python evaluate.py --mode grid
python evaluate.py --mode figures
```

These modes are intended to evaluate retrieval strategies, tune the refusal threshold, inspect answer/citation behavior, compare configurations, and examine the effect of figure chunks.

**Evaluation results should be generated on the documents and test questions used for your experiment. No performance scores are claimed in this README.**

---

## Configuration

Main configuration values are defined in `config.py` and can include:

| Setting | Purpose |
|---|---|
| `RAG_PROFILE` | Selects the `cpu` or `colab` generation profile. |
| `EMBED_MODEL` | Sentence Transformers embedding model. |
| `RERANK_MODEL` | Cross-encoder reranking model. |
| `CHUNK_SIZE` | Number of characters targeted per text chunk. |
| `CHUNK_OVERLAP` | Overlap between neighboring chunks. |
| `TOP_K` | Number of retrieved passages used for answering. |
| `CANDIDATES` | Number of candidates considered during retrieval. |
| `GEMINI_API_KEY` | Optional key for figure descriptions. |
| `VISION_MODEL` | Gemini model used for vision requests. |

---

## Limitations

- Figure and vector-graphic detection is heuristic; not every diagram or chart is guaranteed to be detected.
- Detailed figure descriptions require a working Gemini Vision API configuration. Without it, the system can use captions and surrounding text but cannot fully interpret the visual content.
- Vision-generated descriptions can misread labels, values, or chart trends.
- Complex multi-column PDF layouts may produce imperfect reading order.
- Table extraction depends on the PDF structure and may not work for every table.
- Mathematical equations may be extracted as ordinary text rather than structured equations.
- Local language-model generation can be slow on CPU and may be less capable than larger models.
- Answers should be checked against their cited PDF pages, especially for diagrams, numerical values, and technical claims.

---

## Acknowledgements

This project brings together open-source tools and pretrained models from the Python, PyMuPDF, Hugging Face, Sentence Transformers, and FAISS ecosystems, with optional Gemini Vision integration.

## License

Choose and add a license before distributing the project (for example, the MIT License). Make sure the licenses of included models, libraries, and datasets are compatible with your intended use.
