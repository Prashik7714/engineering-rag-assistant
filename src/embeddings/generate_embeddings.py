import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "document_chunks.json"
)

EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"

EMBEDDINGS_FILE = (
    EMBEDDINGS_DIR / "document_embeddings.npy"
)

METADATA_FILE = (
    EMBEDDINGS_DIR / "document_metadata.json"
)


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "BAAI/bge-small-en-v1.5"

BATCH_SIZE = 32


# ==========================================
# 3. LOAD DOCUMENT CHUNKS
# ==========================================

def load_chunks():

    print("\nLoading document chunks...")

    with open(
        CHUNKS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    print("Total chunks:", len(chunks))

    return chunks


# ==========================================
# 4. LOAD EMBEDDING MODEL
# ==========================================

def load_embedding_model():

    print("\nLoading BGE embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    return model


# ==========================================
# 5. GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(model, chunks):

    print("\nGenerating embeddings...")

    texts = [
        chunk["content"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    print("Embedding generation completed!")

    print("Embedding shape:", embeddings.shape)

    return embeddings


# ==========================================
# 6. SAVE EMBEDDINGS AND METADATA
# ==========================================

def save_outputs(embeddings, chunks):

    EMBEDDINGS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        EMBEDDINGS_FILE,
        embeddings
    )

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nFiles saved successfully!")

    print("Embeddings:", EMBEDDINGS_FILE)

    print("Metadata:", METADATA_FILE)


# ==========================================
# 7. MAIN PIPELINE
# ==========================================

def main():

    print("\n===================================")
    print("ENGINEERING RAG EMBEDDING PIPELINE")
    print("===================================")

    chunks = load_chunks()

    if not chunks:

        print("No chunks found. Stopping process.")

        return

    model = load_embedding_model()

    embeddings = generate_embeddings(
        model,
        chunks
    )

    save_outputs(
        embeddings,
        chunks
    )

    print("\n===================================")
    print("EMBEDDING PIPELINE COMPLETED")
    print("===================================")

    print("Total chunks:", len(chunks))

    print("Vector dimensions:", embeddings.shape[1])


if __name__ == "__main__":

    main()