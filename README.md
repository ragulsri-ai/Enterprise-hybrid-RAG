# Enterprise Hybrid RAG API

A production-ready **Hybrid RAG (BM25 + Dense Vector)** & Document Intelligence REST API built with FastAPI, ChromaDB, `rank-bm25`, Sentence Transformers, Cross-Encoder reranking, RapidOCR, and Groq LLM.

## Architecture

```text
PDF Upload (1 or more, 1 MB streaming)
   │
   ▼
PDF Parser (PyMuPDF + RapidOCR fallback at 200 DPI for scanned pages)
   │
   ▼
Pure-Python Chunker (200-word chunks, 40-word overlap, deterministic IDs)
   │
   ├──────────────────────────┐
   ▼                          ▼
ChromaDB (VectorStore)     BM25Store (In-memory)
BAAI/bge-small-en-v1.5     Keyword / exact-match
(batched, 100 chunks/batch)
   │                          │
   └──────────┬───────────────┘
              ▼
   Reciprocal Rank Fusion (RRF, k=60)
              │
              ▼
   Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)
              │
              ▼
   Groq LLM (Grounded answer + source citations)
```

## Key Features
- **Hybrid Search + Reranking:** Combines semantic similarity (ChromaDB + `BAAI/bge-small-en-v1.5`) and keyword search (`BM25Okapi`) via Reciprocal Rank Fusion (`k=60`), then reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Large & Multiple PDFs:** Streams uploads in `1 MB` chunks, processes files asynchronously via FastAPI `BackgroundTasks`, and embeds/upserts in batches of `100` chunks.
- **Scanned PDF Support (OCR):** Automatically falls back to `RapidOCR` (`200 DPI`) when a PDF page has no extractable text.
- **Deterministic Chunk IDs:** Uses `{source_file}_p{page_number}_c{chunk_index}` so re-ingesting a PDF updates existing records without duplicates.

---

## Quick Start

### 1. Configure Environment
Copy `.env.example` to `.env` and add your Groq API key:
```powershell
Copy-Item .env.example .env
```

```env
llm_api_key=your_groq_api_key_here
model_name=llama-3.1-8b-instant
chroma_persist_dir=data/chroma_db
chroma_collection_name=documents
```

### 2. Install Dependencies
```powershell
uv pip install -r requirements.txt
```

### 3. Run the API Server
```powershell
uvicorn app.main:app --reload
```
Open Swagger UI at `http://127.0.0.1:8000/docs`.

### Docker
```powershell
docker compose up --build
```

---

## API Samples

### 1. Health Check (`GET /health`)
```bash
curl http://127.0.0.1:8000/health
```
**Sample Response (`200 OK`):**
```json
{
  "status": "ok",
  "model": "llama-3.1-8b-instant"
}
```

### 2. Ingest One or Multiple PDFs (`POST /ingest`)
```bash
curl -X POST "http://127.0.0.1:8000/ingest" \
  -F "files=@report.pdf" \
  -F "files=@scanned_invoice.pdf"
```
**Sample Response (`202 Accepted`):**
```json
{
  "queued_files": ["report.pdf", "scanned_invoice.pdf"],
  "message": "Queued 2 PDF(s) for background ingestion."
}
```

### 3. Check Background Ingestion Progress (`GET /ingest/status`)
```bash
curl http://127.0.0.1:8000/ingest/status
```
**Sample Response (`200 OK`):**
```json
{
  "files": {
    "report.pdf": {
      "status": "completed",
      "pages": 12,
      "chunks": 38,
      "error": null
    },
    "scanned_invoice.pdf": {
      "status": "completed",
      "pages": 2,
      "chunks": 4,
      "error": null
    }
  }
}
```

### 4. Query Documents (`POST /query`)
```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Hybrid RAG?",
    "top_k": 3,
    "use_reranker": true
  }'
```
**Sample Response (`200 OK`):**
```json
{
  "question": "What is Hybrid RAG?",
  "answer": "Hybrid RAG combines BM25 keyword search and dense vector search using Reciprocal Rank Fusion (Source: report.pdf, Page 1).",
  "sources": [
    {
      "chunk_id": "report.pdf_p1_c0",
      "text": "Hybrid RAG combines BM25 and dense vector search...",
      "source_file": "report.pdf",
      "page_number": 1,
      "score": 0.95
    }
  ]
}
```

---

## Tests & Numbers

Run the automated test suite with:
```powershell
pytest tests/test_chunker.py tests/test_hybrid_search.py tests/test_api.py -v
```

### Latest Test Run Summary
- **Total Passed:** **11 / 11** (`100%` pass rate)
- **Execution Time:** `17.48s` (Python `3.14.9`, `pytest 9.2.0`)
- **Breakdown by Module:**
  - `tests/test_chunker.py` — **4 passed** (basic word overlap, empty input handling, invalid parameter validation, deterministic chunk IDs)
  - `tests/test_hybrid_search.py` — **3 passed** (BM25 keyword retrieval, Reciprocal Rank Fusion scoring, hybrid search with & without reranker)
  - `tests/test_api.py` — **4 passed** (`GET /health`, non-PDF rejection `400`, multi-PDF `202` + `/ingest/status`, `POST /query` answer & sources)

### Evaluation Scripts
Update `evaluation/golden_dataset.json` with your ingested PDFs and run:
```powershell
python -m evaluation.retrieval_eval
python -m evaluation.ragas_eval
```
