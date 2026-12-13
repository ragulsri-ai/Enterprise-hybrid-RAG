from app.models.schemas import RetrievedChunk
from app.retrieval.bm25_store import BM25Store
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import VectorStore


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Combine vector and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    chunk_by_id: dict[str, RetrievedChunk] = {}

    for results in (vector_results, bm25_results):
        for rank, chunk in enumerate(results, start=1):
            chunk_by_id[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)

    fused: list[RetrievedChunk] = []
    for cid in sorted_ids[:top_k]:
        fused.append(chunk_by_id[cid].model_copy(update={"score": scores[cid]}))
    return fused


class HybridSearcher:
    """Runs vector + BM25 search, merges with RRF, and optionally reranks."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.reranker = reranker

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        """Retrieve the best matching chunks using hybrid search."""
        candidate_k = top_k * 2
        vector_results = self.vector_store.search(query, top_k=candidate_k)
        bm25_results = self.bm25_store.search(query, top_k=candidate_k)

        fused = reciprocal_rank_fusion(
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=candidate_k,
        )

        if use_reranker and self.reranker is not None and fused:
            return self.reranker.rerank(query, fused, top_k=top_k)

        return fused[:top_k]

