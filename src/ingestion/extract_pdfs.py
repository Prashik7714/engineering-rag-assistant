import json
import hashlib
from pathlib import Path

import pymupdf


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "extracted_pages.json"


# ==========================================
# 2. CATEGORY DETECTION
# ==========================================

def detect_category(pdf_path):

    category = pdf_path.parent.name.lower()

    return category


# ==========================================
# 3. GENERATE DOCUMENT ID
# ==========================================

def generate_document_id(pdf_path):

    file_hash = hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()

    return file_hash[:16]


# ==========================================
# 4. EXTRACT PDF CONTENT
# ==========================================

def extract_pdf(pdf_path):

    print(f"\nProcessing: {pdf_path.name}")

    document_id = generate_document_id(pdf_path)

    category = detect_category(pdf_path)

    extracted_pages = []

    try:

        with pymupdf.open(pdf_path) as pdf:

            print("Total pages:", len(pdf))

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text")

                text = text.strip()

                if not text:
                    print(f"Warning: No extractable text on page {page_number}")
                    continue

                page_data = {

                    "document_id": document_id,

                    "source": pdf_path.name,

                    "file_path": str(
                        pdf_path.relative_to(RAW_DIR)
                    ),

                    "category": category,

                    "page_number": page_number,

                    "content": text

                }

                extracted_pages.append(page_data)

        print(
            "Successfully extracted pages:",
            len(extracted_pages)
        )

        return extracted_pages

    except Exception as error:

        print("Error processing PDF:", pdf_path.name)

        print("Reason:", error)

        return []


# ==========================================
# 5. PROCESS ALL PDF DOCUMENTS
# ==========================================

def process_all_pdfs():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pdf_files = list(
        RAW_DIR.rglob("*.pdf")
    )

    pdf_files += [
        path for path in RAW_DIR.rglob("*.PDF")
        if path not in pdf_files
    ]

    print("\n===================================")
    print("ENGINEERING RAG PDF INGESTION")
    print("===================================")

    print("PDF files discovered:", len(pdf_files))

    all_pages = []

    successful_documents = 0

    failed_documents = 0

    for pdf_path in pdf_files:

        extracted_pages = extract_pdf(pdf_path)

        if extracted_pages:

            all_pages.extend(extracted_pages)

            successful_documents += 1

        else:

            failed_documents += 1


    # ======================================
    # 6. SAVE EXTRACTED DATA
    # ======================================

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_pages,
            file,
            ensure_ascii=False,
            indent=4
        )


    # ======================================
    # 7. FINAL REPORT
    # ======================================

    print("\n===================================")
    print("INGESTION COMPLETED")
    print("===================================")

    print("Total PDFs discovered:", len(pdf_files))

    print("Successfully processed:", successful_documents)

    print("Failed or empty PDFs:", failed_documents)

    print("Total pages extracted:", len(all_pages))

    print("Output saved at:", OUTPUT_FILE)


# ==========================================
# 8. EXECUTE PROGRAM
# ==========================================

if __name__ == "__main__":

    process_all_pdfs()