from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Request, UploadFile

from app.config import settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_parser import extract_pages
from app.models.schemas import (
    BatchIngestResponse,
    IngestStatusResponse,
    QueryRequest,
    QueryResponse,
)

router = APIRouter()

UPLOAD_DIR = Path("data/raw_pdfs")
READ_CHUNK_BYTES = 1024 * 1024  # 1 MB per read to avoid loading huge PDFs into RAM


def process_pdf_background(pdf_path: Path, filename: str, app_state) -> None:
    """Extract, chunk, and index a PDF in the background."""
    app_state.ingest_status[filename] = {
        "status": "processing",
        "pages": 0,
        "chunks": 0,
        "error": None,
    }
    try:
        pages = extract_pages(pdf_path)
        if not pages:
            app_state.ingest_status[filename] = {
                "status": "failed",
                "pages": 0,
                "chunks": 0,
                "error": "No readable or OCR text found in PDF.",
            }
            return

        chunks = chunk_pages(
            pages=pages,
            source_file=filename,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        app_state.vector_store.add_chunks(chunks)
        app_state.bm25_store.add_chunks(chunks)

        app_state.ingest_status[filename] = {
            "status": "completed",
            "pages": len(pages),
            "chunks": len(chunks),
            "error": None,
        }
    except Exception as exc:
        app_state.ingest_status[filename] = {
            "status": "failed",
            "pages": 0,
            "chunks": 0,
            "error": str(exc),
        }


@router.get("/health")
def health_check() -> dict[str, str]:
    """Check if the API is running."""
    return {"status": "ok", "model": settings.model_name}


@router.post("/ingest", response_model=BatchIngestResponse, status_code=202)
async def ingest_pdfs(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
) -> BatchIngestResponse:
    """Upload one or more PDFs (including large/scanned ones) and index in the background."""
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF file.")

    for file in files:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF files are supported. Invalid file: {file.filename}",
            )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    queued_files: list[str] = []

    for file in files:
        safe_name = Path(file.filename).name
        pdf_path = UPLOAD_DIR / safe_name

        # Stream file to disk in 1 MB chunks so huge PDFs don't fill RAM
        with pdf_path.open("wb") as out_file:
            while chunk := await file.read(READ_CHUNK_BYTES):
                out_file.write(chunk)

        request.app.state.ingest_status[safe_name] = {
            "status": "queued",
            "pages": 0,
            "chunks": 0,
            "error": None,
        }
        background_tasks.add_task(
            process_pdf_background,
            pdf_path,
            safe_name,
            request.app.state,
        )
        queued_files.append(safe_name)

    return BatchIngestResponse(
        queued_files=queued_files,
        message=f"Queued {len(queued_files)} PDF(s) for background ingestion.",
    )


@router.get("/ingest/status", response_model=IngestStatusResponse)
def get_ingest_status(request: Request) -> IngestStatusResponse:
    """Check the progress of background PDF ingestion jobs."""
    return IngestStatusResponse(files=request.app.state.ingest_status)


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
