from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Shared contract for a single text chunk extracted from a PDF."""

    chunk_id: str = Field(..., description="Unique deterministic ID, e.g., 'policy_p3_c0'")
    text: str = Field(..., min_length=10, description="Cleaned text content of the chunk")
    source_file: str = Field(..., description="Original PDF filename")
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    chunk_index: int = Field(..., ge=0, description="Sequential index of chunk on that page")


class IngestResponse(BaseModel):
    """Response returned after uploading and indexing a PDF."""

    filename: str
    pages_processed: int
    chunks_created: int
    message: str


class BatchIngestResponse(BaseModel):
    """Response returned when one or more PDFs are queued for background ingestion."""

    queued_files: list[str]
    message: str


class IngestStatusResponse(BaseModel):
    """Status of background PDF ingestion jobs."""

    files: dict[str, dict]


class QueryRequest(BaseModel):
    """Request body for asking a question against indexed documents."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool = True


class RetrievedChunk(BaseModel):
    """A retrieved chunk with its relevance score."""

    chunk_id: str
    text: str
    source_file: str
    page_number: int
    score: float


class QueryResponse(BaseModel):
    """Final RAG answer along with the supporting source chunks."""

    question: str
    answer: str
    sources: list[RetrievedChunk]
