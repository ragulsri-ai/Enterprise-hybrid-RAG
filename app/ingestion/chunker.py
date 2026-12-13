import re
from pathlib import Path
from app.models.schemas import DocumentChunk


class RecursiveChunker:
    """Splits page text into overlapping chunks using hierarchical separators."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively splits text until every piece is <= chunk_size."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chosen_sep = ""
        remaining_seps = []
        for idx, sep in enumerate(separators):
            if sep == "" or sep in text:
                chosen_sep = sep
                remaining_seps = separators[idx + 1 :]
                break

        if chosen_sep == "":
            splits = [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]
            return [s.strip() for s in splits if s.strip()]

        raw_parts = text.split(chosen_sep)
        final_pieces: list[str] = []
        current_buffer = ""

        for part in raw_parts:
            part = part.strip()
            if not part:
                continue

            if len(part) > self.chunk_size:
                if current_buffer:
                    final_pieces.append(current_buffer)
                    current_buffer = ""
                final_pieces.extend(self._split_text(part, remaining_seps))
                continue

            candidate = (
                f"{current_buffer}{chosen_sep}{part}" if current_buffer else part
            )
            if len(candidate) <= self.chunk_size:
                current_buffer = candidate
            else:
                if current_buffer:
                    final_pieces.append(current_buffer)
                current_buffer = part

        if current_buffer:
            final_pieces.append(current_buffer)

        return final_pieces

    def _apply_overlap(self, pieces: list[str]) -> list[str]:
        """Prepends trailing characters from the previous chunk for context continuity."""
        if self.chunk_overlap <= 0 or len(pieces) <= 1:
            return pieces

        overlapped: list[str] = [pieces[0]]
        for i in range(1, len(pieces)):
            prev_tail = pieces[i - 1][-self.chunk_overlap :].lstrip()
            merged = f"{prev_tail} {pieces[i]}".strip() if prev_tail else pieces[i]
            overlapped.append(merged)

        return overlapped

    def chunk_pages(self, pages_data: list[dict]) -> list[DocumentChunk]:
        """Converts parsed page dictionaries into validated DocumentChunk objects."""
        all_chunks: list[DocumentChunk] = []

        for page in pages_data:
            source_file = page["source_file"]
            page_number = page["page_number"]
            text = page["text"]

            file_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(source_file).stem).lower()

            raw_pieces = self._split_text(text, self.separators)
            final_pieces = self._apply_overlap(raw_pieces)

            for chunk_idx, text_piece in enumerate(final_pieces):
                if len(text_piece.strip()) < 10:
                    continue

                chunk_id = f"{file_stem}_p{page_number}_c{chunk_idx}"
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=text_piece.strip(),
                        source_file=source_file,
                        page_number=page_number,
                        chunk_index=chunk_idx,
                    )
                )

        return all_chunks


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
            if len(piece.strip()) < 10:
                continue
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
