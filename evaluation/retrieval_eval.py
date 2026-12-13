import json
from pathlib import Path

from app.config import settings
from app.retrieval.bm25_store import BM25Store
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import VectorStore


def evaluate_retrieval(dataset_path: str = "evaluation/golden_dataset.json", top_k: int = 5) -> None:
    """Measure how often the expected source appears in the top_k retrieved chunks."""
    items = json.loads(Path(dataset_path).read_text(encoding="utf-8"))

    vector_store = VectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
    )
    bm25_store = BM25Store()
    bm25_store.add_chunks(vector_store.get_all_chunks())
    reranker = CrossEncoderReranker(model_name=settings.reranker_model)
    searcher = HybridSearcher(vector_store, bm25_store, reranker)

    hits = 0
    for item in items:
        results = searcher.search(item["question"], top_k=top_k)
        sources = [r.source_file for r in results]
        matched = item["expected_source"] in sources
        if matched:
            hits += 1
        print(f"Q: {item['question']} | Hit: {matched} | Sources: {sources}")

    hit_rate = hits / len(items) if items else 0.0
    print(f"\nRecall@{top_k}: {hit_rate:.2%} ({hits}/{len(items)})")


if __name__ == "__main__":
    evaluate_retrieval()

