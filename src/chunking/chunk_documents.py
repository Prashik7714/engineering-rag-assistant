import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_pages.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "document_chunks.json"
)


# ==========================================
# 2. CHUNKING CONFIGURATION
# ==========================================

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 250


# ==========================================
# 3. INITIALIZE TEXT SPLITTER
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(

    chunk_size=CHUNK_SIZE,

    chunk_overlap=CHUNK_OVERLAP,

    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ],

    length_function=len

)


# ==========================================
# 4. LOAD CLEANED DOCUMENTS
# ==========================================

def load_documents():

    print("\nLoading cleaned research pages...")

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        pages = json.load(file)

    print("Total pages loaded:", len(pages))

    return pages


# ==========================================
# 5. CHUNK DOCUMENTS
# ==========================================

def create_chunks(pages):

    all_chunks = []

    for page in pages:

        content = page["content"]

        if not content.strip():
            continue

        # Split the page into smaller passages
        text_chunks = text_splitter.split_text(content)

        for index, chunk_content in enumerate(
            text_chunks,
            start=1
        ):

            chunk = {

                "chunk_id": (
                    f'{page["document_id"]}'
                    f'_page_{page["page_number"]}'
                    f'_chunk_{index}'
                ),

                "document_id": page["document_id"],

                "source": page["source"],

                "file_path": page["file_path"],

                "category": page["category"],

                "page_number": page["page_number"],

                "chunk_index": index,

                "character_count": len(chunk_content),

                "content": chunk_content

            }

            all_chunks.append(chunk)

    return all_chunks


# ==========================================
# 6. SAVE CHUNKS
# ==========================================

def save_chunks(chunks):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )


# ==========================================
# 7. MAIN PIPELINE
# ==========================================

def main():

    print("\n===================================")
    print("ENGINEERING RAG CHUNKING PIPELINE")
    print("===================================")

    pages = load_documents()

    chunks = create_chunks(pages)

    save_chunks(chunks)

    print("\n===================================")
    print("CHUNKING COMPLETED")
    print("===================================")

    print("Total pages:", len(pages))

    print("Total chunks generated:", len(chunks))

    print("Chunk size:", CHUNK_SIZE)

    print("Chunk overlap:", CHUNK_OVERLAP)

    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":

    main()