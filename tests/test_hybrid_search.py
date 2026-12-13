from app.models.schemas import DocumentChunk, RetrievedChunk
from app.retrieval.bm25_store import BM25Store
from app.retrieval.hybrid_search import HybridSearcher, reciprocal_rank_fusion


class FakeVectorStore:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self._results = results

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        return self._results[:top_k]


class FakeReranker:
    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        # Reverse order just to verify reranker was called
        return list(reversed(chunks))[:top_k]


def test_bm25_store_finds_matching_chunk():
    store = BM25Store()
    store.add_chunks([
        DocumentChunk(
            chunk_id="a_p1_c0",
            text="FastAPI is a modern Python web framework",
            source_file="a.pdf",
            page_number=1,
            chunk_index=0,
        ),
        DocumentChunk(
            chunk_id="a_p1_c1",
            text="Bananas and apples are healthy fruits",
            source_file="a.pdf",
            page_number=1,
            chunk_index=1,
        ),
        DocumentChunk(
            chunk_id="a_p1_c2",
            text="Docker containers package software reliably",
            source_file="a.pdf",
            page_number=1,
            chunk_index=2,
        ),
    ])

    results = store.search("Python framework", top_k=2)
    assert len(results) == 1
    assert results[0].chunk_id == "a_p1_c0"


def test_reciprocal_rank_fusion_combines_scores():
    c1 = RetrievedChunk(chunk_id="c1", text="one", source_file="f.pdf", page_number=1, score=0.9)
    c2 = RetrievedChunk(chunk_id="c2", text="two", source_file="f.pdf", page_number=1, score=0.8)

    # c2 appears in both lists, so it should rank first after fusion
    fused = reciprocal_rank_fusion(
        vector_results=[c1, c2],
        bm25_results=[c2],
        top_k=2,
    )
    assert fused[0].chunk_id == "c2"
    assert len(fused) == 2


def test_hybrid_searcher_without_and_with_reranker():
    c1 = RetrievedChunk(chunk_id="c1", text="FastAPI guide", source_file="f.pdf", page_number=1, score=0.9)
    c2 = RetrievedChunk(chunk_id="c2", text="Docker guide", source_file="f.pdf", page_number=2, score=0.7)

    bm25 = BM25Store()
    bm25.add_chunks([
        DocumentChunk(chunk_id="c1", text="FastAPI guide", source_file="f.pdf", page_number=1, chunk_index=0),
        DocumentChunk(chunk_id="c2", text="Docker guide", source_file="f.pdf", page_number=2, chunk_index=1),
    ])

    searcher = HybridSearcher(
        vector_store=FakeVectorStore([c1, c2]),
        bm25_store=bm25,
        reranker=FakeReranker(),
    )

    no_rerank = searcher.search("FastAPI", top_k=2, use_reranker=False)
    assert no_rerank[0].chunk_id == "c1"

    with_rerank = searcher.search("FastAPI", top_k=2, use_reranker=True)
    assert with_rerank[0].chunk_id == "c2"

