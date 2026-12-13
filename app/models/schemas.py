from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Shared contract for a single text chunk extracted from a PDF."""

    chunk_id: str
    text: str
    source_file: str
    page_number: int
    chunk_index: int


class IngestResponse(BaseModel):
    """Response returned after uploading and indexing a PDF."""

    filename: str
    pages_processed: int
    chunks_created: int
    message: str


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

