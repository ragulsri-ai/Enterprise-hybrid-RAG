from pathlib import Path
import fitz

_ocr_engine = None


def _get_ocr_engine():
    """Lazy-load RapidOCR only when a scanned/image page is encountered."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _ocr_page(page: fitz.Page) -> str:
    """Render a PDF page to an image and extract text using OCR."""
    pix = page.get_pixmap(dpi=200)
    img_bytes = pix.tobytes("png")
    ocr = _get_ocr_engine()
    result, _ = ocr(img_bytes)
    if not result:
        return ""
    lines = [item[1] for item in result if len(item) > 1 and item[1]]
    return "\n".join(lines).strip()


def extract_pages(pdf_path: str | Path, use_ocr: bool = True) -> list[dict]:
    """Extract text from each page of a PDF, falling back to OCR for scanned pages."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pages: list[dict] = []
    with fitz.open(path) as doc:
        for index, page in enumerate(doc):
            text = page.get_text("text").strip()
            if not text and use_ocr:
                text = _ocr_page(page)

            if text:
                pages.append({
                    "page_number": index + 1,
                    "text": text,
                })

    return pages
