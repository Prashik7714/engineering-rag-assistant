import json
import re
from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "extracted_pages.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_pages.json"
)


# ==========================================
# 2. TEXT CLEANING FUNCTION
# ==========================================

def clean_text(text):

    # Remove unwanted control characters
    text = re.sub(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]",
        "",
        text
    )

    # Replace non-breaking spaces
    text = text.replace("\u00a0", " ")

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove excessive spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces at the beginning and end of lines
    text = "\n".join(
        line.strip()
        for line in text.split("\n")
    )

    # Replace three or more consecutive newlines
    # with two newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# 3. PROCESS EXTRACTED DOCUMENTS
# ==========================================

def preprocess_documents():

    print("\nLoading extracted research papers...")

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        pages = json.load(file)

    cleaned_pages = []

    for page in pages:

        original_content = page["content"]

        cleaned_content = clean_text(original_content)

        # Preserve the original metadata
        cleaned_page = page.copy()

        cleaned_page["content"] = cleaned_content

        # Ignore empty pages
        if cleaned_content:

            cleaned_pages.append(cleaned_page)

    # Save cleaned data

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            cleaned_pages,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n===================================")
    print("TEXT PREPROCESSING COMPLETED")
    print("===================================")

    print("Original pages:", len(pages))

    print("Cleaned pages:", len(cleaned_pages))

    print("Output:", OUTPUT_FILE)


# ==========================================
# 4. EXECUTE PROGRAM
# ==========================================

if __name__ == "__main__":

    preprocess_documents()