import pytest

from app.ingestion.chunker import chunk_pages, chunk_text


def test_chunk_text_basic_overlap():
    text = "one two three four five six seven"
    chunks = chunk_text(text, chunk_size=4, chunk_overlap=1)

    assert chunks == [
        "one two three four",
        "four five six seven",
    ]


def test_chunk_text_empty_returns_empty_list():
    assert chunk_text("   ", chunk_size=4, chunk_overlap=1) == []


def test_chunk_text_invalid_params_raise():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=4, chunk_overlap=4)


def test_chunk_pages_deterministic_ids():
    pages = [
        {"page_number": 1, "text": "alpha beta gamma delta"},
        {"page_number": 2, "text": "epsilon zeta"},
    ]
    chunks = chunk_pages(pages, source_file="report.pdf", chunk_size=3, chunk_overlap=1)

    assert len(chunks) == 3
    assert chunks[0].chunk_id == "report.pdf_p1_c0"
    assert chunks[1].chunk_id == "report.pdf_p1_c1"
    assert chunks[2].chunk_id == "report.pdf_p2_c0"
    assert chunks[2].page_number == 2

