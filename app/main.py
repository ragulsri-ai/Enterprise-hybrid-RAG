from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import settings
from app.generation.llm_service import LLMService
from app.retrieval.bm25_store import BM25Store
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import VectorStore


def init_app_state(app: FastAPI) -> None:
    """Create and attach all RAG services to app.state."""
    vector_store = VectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
    )
    bm25_store = BM25Store()
    reranker = CrossEncoderReranker(model_name=settings.reranker_model)

    app.state.vector_store = vector_store
    app.state.bm25_store = bm25_store
    app.state.hybrid_searcher = HybridSearcher(
        vector_store=vector_store,
        bm25_store=bm25_store,
        reranker=reranker,
    )
    app.state.llm_service = LLMService(
        api_key=settings.llm_api_key,
        model_name=settings.model_name,
    )
    app.state.ingest_status = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load existing chunks from ChromaDB into BM25 when the server starts."""
    existing_chunks = app.state.vector_store.get_all_chunks()
    if existing_chunks:
        app.state.bm25_store.add_chunks(existing_chunks)
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    application = FastAPI(
        title="Enterprise Hybrid RAG API",
        version="1.0.0",
        lifespan=lifespan,
    )
    init_app_state(application)
    application.include_router(router)
    return application


app = create_app()
