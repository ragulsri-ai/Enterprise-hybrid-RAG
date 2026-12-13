from fastapi.testclient import TestClient

import app.api.routes as routes_module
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


class FakeVectorStore:
    def add_chunks(self, chunks, batch_size: int = 100) -> int:
        return len(chunks)

    def get_all_chunks(self):
        return []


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
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
    )
    assert response.status_code == 400
    assert "Only PDF files" in response.json()["detail"]


def test_ingest_multiple_pdfs_and_status(monkeypatch, tmp_path):
    monkeypatch.setattr(routes_module, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        routes_module,
        "extract_pages",
        lambda path: [{"page_number": 1, "text": "Sample PDF text for testing."}],
    )

    app = create_app()
    app.state.vector_store = FakeVectorStore()
    client = TestClient(app)

    response = client.post(
        "/ingest",
        files=[
            ("files", ("one.pdf", b"%PDF-1.4 dummy1", "application/pdf")),
            ("files", ("two.pdf", b"%PDF-1.4 dummy2", "application/pdf")),
        ],
    )
    assert response.status_code == 202
    data = response.json()
    assert data["queued_files"] == ["one.pdf", "two.pdf"]

    status_resp = client.get("/ingest/status")
    assert status_resp.status_code == 200
    files_status = status_resp.json()["files"]
    assert files_status["one.pdf"]["status"] == "completed"
    assert files_status["two.pdf"]["status"] == "completed"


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
