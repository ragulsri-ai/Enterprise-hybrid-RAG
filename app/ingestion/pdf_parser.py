from pathlib import Path
import fitz


def extract_pages(pdf_path: str | Path) -> list[dict]:
    """Extract non-empty text from each page of a PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pages: list[dict] = []
    with fitz.open(path) as doc:
        for index, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "page_number": index + 1,
                    "text": text,
                })

    return pages

