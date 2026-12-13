from fastapi.testclient import TestClient

from app.main import create_app
from app.models.schemas import RetrievedChunk


class FakeSearcher:
    def search(self, query: str, top_k: int = 5, use_reranker: bool = True) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="doc.pdf_p1_c0",
                text="Hybrid RAG combines BM25 and dense vector search.",
                source_file="doc.pdf",
                page_number=1,
                score=0.95,
            )
        ]


class FakeLLMService:
    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        return f"Answer based on {len(chunks)} chunk(s)."


def test_health_endpoint():
    app = create_app()
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_rejects_non_pdf():
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/ingest",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400
    assert "Only PDF files" in response.json()["detail"]


def test_query_endpoint_returns_answer_and_sources():
    app = create_app()
    app.state.hybrid_searcher = FakeSearcher()
    app.state.llm_service = FakeLLMService()
    client = TestClient(app)

    response = client.post(
        "/query",
        json={"question": "What is Hybrid RAG?", "top_k": 3, "use_reranker": True},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["question"] == "What is Hybrid RAG?"
    assert "1 chunk" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_file"] == "doc.pdf"

