# Project Rules & Context: Enterprise Hybrid RAG API

## 1. Project Overview & Tech Stack
- **Goal:** Production-grade Hybrid RAG (BM25 + Dense Vector) & Document Intelligence REST API with automated evaluation.
- **Language & Runtime:** Python 3.11+ with strict type hints (`typing`) and Pydantic v2 models.
- **Core Stack:** FastAPI, Uvicorn, PyMuPDF (`fitz`), `sentence-transformers` (`BAAI/bge-small-en-v1.5`), ChromaDB (local persistent), `rank-bm25`, Cross-Encoder reranking, OpenAI-compatible LLM client, `pytest`, Docker.

## 2. Architecture & Team Ownership
- **Member 1 (Data & Retrieval):** `app/ingestion/` (`pdf_parser.py`, `chunker.py`) and `app/retrieval/` (`vector_store.py`, `bm25_store.py`, `hybrid_search.py`, `reranker.py`).
- **Member 2 (API, LLM & Eval):** `app/config.py`, `app/main.py`, `app/api/routes.py`, `app/generation/llm_service.py`, `evaluation/`, `Dockerfile`, `docker-compose.yml`.
- **Shared Contract (`app/models/schemas.py`):** Never modify `DocumentChunk` fields (`chunk_id`, `text`, `source_file`, `page_number`, `chunk_index`) without updating both ingestion and API consumers.

## 3. Coding & Mentoring Guidelines
- **Teaching Mode:** Explain *why* a pattern is chosen before writing large blocks of code. Do not dump entire modules at once unless explicitly requested.
- **Pure Python Chunker:** Keep `app/ingestion/chunker.py` implemented in pure Python without LangChain wrappers.
- **Deterministic IDs:** Always format chunk IDs deterministically (`{source_file}_p{page_number}_c{chunk_index}`) to prevent duplicate records on re-ingestion.
- **Security & Storage:** Never hardcode API keys; read all secrets via `pydantic_settings.BaseSettings` in `app/config.py`. Keep `data/` and `.env` untracked in Git.

## 4. Git & Testing Standards
- Never push directly to `main`. Work on feature branches (e.g., `feat/api-foundation`, `feat/ingestion-pipeline`).
- Every new endpoint or module must include corresponding unit/integration tests under `tests/` runnable via `pytest`.s