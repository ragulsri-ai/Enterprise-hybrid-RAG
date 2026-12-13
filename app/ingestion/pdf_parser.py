import re
from pathlib import Path
import fitz  # PyMuPDF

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


class PDFParser:
    """Extracts and cleans text page-by-page from PDF documents."""

    def clean_text(self, text: str) -> str:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        lines = [line.strip() for line in text.splitlines()]
        return "\n".join(lines).strip()

    def parse(self, file_path: str, use_ocr: bool = True) -> list[dict]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        pages_data = []
        with fitz.open(path) as doc:
            for page_num, page in enumerate(doc, start=1):
                raw_text = page.get_text("text")
                cleaned_text = self.clean_text(raw_text)

                if not cleaned_text and use_ocr:
                    cleaned_text = self.clean_text(_ocr_page(page))

                if not cleaned_text:
                    continue

                pages_data.append({
                    "source_file": path.name,
                    "page_number": page_num,
                    "text": cleaned_text,
                })

        return pages_data


def extract_pages(pdf_path: str | Path, use_ocr: bool = True) -> list[dict]:
    """Extract text from each page of a PDF, falling back to OCR for scanned pages."""
    return PDFParser().parse(str(pdf_path), use_ocr=use_ocr)
