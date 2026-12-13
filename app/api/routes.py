from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.config import settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_parser import extract_pages
from app.models.schemas import IngestResponse, QueryRequest, QueryResponse

router = APIRouter()

UPLOAD_DIR = Path("data/raw_pdfs")


@router.get("/health")
def health_check() -> dict[str, str]:
    """Check if the API is running."""
    return {"status": "ok", "model": settings.model_name}


@router.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(
    request: Request,
    file: UploadFile = File(...),
) -> IngestResponse:
    """Upload a PDF, split it into chunks, and index it for hybrid search."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    pdf_path = UPLOAD_DIR / safe_name

    content = await file.read()
    pdf_path.write_bytes(content)

    pages = extract_pages(pdf_path)
    if not pages:
        raise HTTPException(status_code=400, detail="No readable text found in PDF.")

    chunks = chunk_pages(
        pages=pages,
        source_file=safe_name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    vector_store = request.app.state.vector_store
    bm25_store = request.app.state.bm25_store

    vector_store.add_chunks(chunks)
    bm25_store.add_chunks(chunks)

    return IngestResponse(
        filename=safe_name,
        pages_processed=len(pages),
        chunks_created=len(chunks),
        message="PDF ingested and indexed successfully.",
    )


@router.post("/query", response_model=QueryResponse)
def query_documents(
    request: Request,
    body: QueryRequest,
) -> QueryResponse:
    """Search indexed documents and generate an answer with sources."""
    searcher = request.app.state.hybrid_searcher
    llm_service = request.app.state.llm_service

    sources = searcher.search(
        query=body.question,
        top_k=body.top_k,
        use_reranker=body.use_reranker,
    )
    answer = llm_service.generate_answer(question=body.question, chunks=sources)

    return QueryResponse(
        question=body.question,
        answer=answer,
        sources=sources,
    )

