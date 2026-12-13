from pathlib import Path
import fitz

def pdf(pdpath: str):
    doc = fitz.open(pdpath)
    page_data =[]

    text = doc.get_page_text(0)
    page_data.append(text.strip())
    doc.close()
    return page_data

pdf_path = pdf(str(Path("data/raw_pdfs/sample.pdf")))

print(pdf_path)