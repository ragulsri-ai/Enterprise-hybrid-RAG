import json
from pathlib import Path

from app.config import settings
from app.generation.llm_service import LLMService
from app.retrieval.bm25_store import BM25Store
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import VectorStore


def evaluate_answers(dataset_path: str = "evaluation/golden_dataset.json", top_k: int = 5) -> None:
    """Run end-to-end RAG and check if expected keywords appear in the generated answer."""
    items = json.loads(Path(dataset_path).read_text(encoding="utf-8"))

    vector_store = VectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
    )
    bm25_store = BM25Store()
    bm25_store.add_chunks(vector_store.get_all_chunks())
    searcher = HybridSearcher(
        vector_store,
        bm25_store,
        CrossEncoderReranker(settings.reranker_model),
    )
    llm = LLMService(api_key=settings.llm_api_key, model_name=settings.model_name)

    total_score = 0.0
    for item in items:
        chunks = searcher.search(item["question"], top_k=top_k)
        answer = llm.generate_answer(item["question"], chunks).lower()
        keywords = [kw.lower() for kw in item["expected_keywords"]]
        matched = sum(1 for kw in keywords if kw in answer)
        score = matched / len(keywords) if keywords else 0.0
        total_score += score
        print(f"Q: {item['question']} | Keyword Score: {score:.2%}")

    avg = total_score / len(items) if items else 0.0
    print(f"\nAverage Answer Keyword Score: {avg:.2%}")


if __name__ == "__main__":
    evaluate_answers()

