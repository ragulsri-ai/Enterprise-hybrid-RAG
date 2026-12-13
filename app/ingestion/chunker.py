from app.models.schemas import DocumentChunk


def chunk_text(
    text: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
) -> list[str]:
    """Split text into overlapping word-based chunks using pure Python."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start += step

    return chunks


def chunk_pages(
    pages: list[dict],
    source_file: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
) -> list[DocumentChunk]:
    """Convert extracted PDF pages into DocumentChunk objects with deterministic IDs."""
    all_chunks: list[DocumentChunk] = []

    for page in pages:
        page_number = page["page_number"]
        text = page["text"]
        pieces = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        for chunk_index, piece in enumerate(pieces):
            chunk_id = f"{source_file}_p{page_number}_c{chunk_index}"
            all_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source_file=source_file,
                    page_number=page_number,
                    chunk_index=chunk_index,
                )
            )

    return all_chunks

