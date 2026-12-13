import chromadb
from sentence_transformers import SentenceTransformer

from app.models.schemas import DocumentChunk, RetrievedChunk


class VectorStore:
    """Stores document chunks and their embeddings in ChromaDB."""

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        embedding_model: str,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self._client = None
        self._collection = None
        self._embedder = None

    def _ensure_ready(self) -> None:
        """Lazy-load ChromaDB client and SentenceTransformer model."""
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name
            )
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model)

    def add_chunks(self, chunks: list[DocumentChunk], batch_size: int = 100) -> int:
        """Embed and upsert chunks into ChromaDB in batches to keep memory low."""
        if not chunks:
            return 0

        self._ensure_ready()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = self._embedder.encode(texts).tolist()

            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=[
                    {
                        "source_file": chunk.source_file,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                    }
                    for chunk in batch
                ],
            )
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Find the top_k most semantically similar chunks for a query."""
        self._ensure_ready()
        total = self._collection.count()
        if total == 0:
            return []

        query_embedding = self._embedder.encode([query]).tolist()
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, total),
        )

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            # Convert distance to a simple similarity score in (0, 1]
            similarity = 1.0 / (1.0 + float(dist))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    source_file=meta["source_file"],
                    page_number=int(meta["page_number"]),
                    score=similarity,
                )
            )
        return retrieved

    def get_all_chunks(self) -> list[DocumentChunk]:
        """Load all stored chunks from ChromaDB (used to rebuild BM25 on startup)."""
        self._ensure_ready()
        if self._collection.count() == 0:
            return []

        data = self._collection.get()
        chunks: list[DocumentChunk] = []
        for chunk_id, text, meta in zip(
            data["ids"], data["documents"], data["metadatas"]
        ):
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=text,
                    source_file=meta["source_file"],
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                )
            )
        return chunks

