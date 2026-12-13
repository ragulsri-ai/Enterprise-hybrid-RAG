from rank_bm25 import BM25Okapi

from app.models.schemas import DocumentChunk, RetrievedChunk


class BM25Store:
    """In-memory keyword search index using BM25."""

    def __init__(self) -> None:
        self._chunk_map: dict[str, DocumentChunk] = {}
        self._chunks: list[DocumentChunk] = []
        self._bm25: BM25Okapi | None = None

    def _tokenize(self, text: str) -> list[str]:
        """Convert text into lowercase word tokens."""
        return text.lower().split()

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Add or update chunks and rebuild the BM25 index."""
        if not chunks:
            return

        for chunk in chunks:
            self._chunk_map[chunk.chunk_id] = chunk

        self._chunks = list(self._chunk_map.values())
        tokenized_corpus = [self._tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return top_k chunks ranked by BM25 keyword score."""
        if self._bm25 is None or not self._chunks:
            return []

        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        scored_pairs = [
            (chunk, float(score))
            for chunk, score in zip(self._chunks, scores)
            if score > 0
        ]
        scored_pairs.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedChunk] = []
        for chunk, score in scored_pairs[:top_k]:
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source_file=chunk.source_file,
                    page_number=chunk.page_number,
                    score=score,
                )
            )
        return results

