from sentence_transformers import CrossEncoder

from app.models.schemas import RetrievedChunk


class CrossEncoderReranker:
    """Reranks candidate chunks using a Cross-Encoder model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    def _ensure_model(self) -> CrossEncoder:
        """Lazy-load the CrossEncoder model on first use."""
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score each (query, chunk) pair and return the top_k highest-scoring chunks."""
        if not chunks:
            return []

        model = self._ensure_model()
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = model.predict(pairs)

        reranked: list[RetrievedChunk] = []
        for chunk, score in zip(chunks, scores):
            reranked.append(
                chunk.model_copy(update={"score": float(score)})
            )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]

