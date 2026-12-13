from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env or environment variables."""

    # LLM settings (Groq)
    llm_api_key: str = ""
    model_name: str = "llama-3.1-8b-instant"

    # ChromaDB vector store settings
    chroma_persist_dir: str = "data/chroma_db"
    chroma_collection_name: str = "documents"

    # Embedding & reranker models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Chunking defaults (words per chunk and overlap)
    chunk_size: int = 200
    chunk_overlap: int = 40

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
