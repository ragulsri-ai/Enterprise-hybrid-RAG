from pathlib import Path
import fitz 

def extract_t_pdf(pdf_path: str) -> list[dict]:
    doc = fitz.open(pdf_path)
    pages_data = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        pages_data.append({
            "page": page_num +1,
            "text": text.strip(),
        })

    doc.close()
    return pages_data

# if __name__ == "__main__":
    

results = extract_t_pdf(str(Path("data/raw_pdfs/sample2.pdf")))

print(f"Total Pages: {len(results)}")
if results:
    print("--- First Page Preview ---")
    print(results[0]["text"][:100000])

