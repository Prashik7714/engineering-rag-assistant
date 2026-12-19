
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "vector_database"

METADATA_FILE = PROJECT_ROOT / "embeddings" / "document_metadata.json"

COLLECTION_NAME = "engineering_knowledge"

MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

TOP_K = 5


# --------------------------------------------------
# 2. LOAD DOCUMENT METADATA
# --------------------------------------------------

def load_documents():

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    return documents


# --------------------------------------------------
# 3. GENERATE QUERY EMBEDDING
# --------------------------------------------------

def generate_query_embedding(query, model):

    formatted_query = QUERY_INSTRUCTION + query

    query_vector = model.encode(
        formatted_query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return query_vector.tolist()


# --------------------------------------------------
# 4. SEMANTIC RETRIEVAL
# --------------------------------------------------

def semantic_search(query, model, client, top_k=TOP_K):

    query_vector = generate_query_embedding(
        query,
        model
    )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True
    ).points

    return results


# --------------------------------------------------
# 5. DISPLAY SEARCH RESULTS
# --------------------------------------------------

def display_results(results):

    print("\n===================================")
    print("SEMANTIC SEARCH RESULTS")
    print("===================================")

    print(f"Retrieved passages: {len(results)}")

    for rank, result in enumerate(results, start=1):

        payload = result.payload

        print(f"\nRank: {rank}")
        print(f"Source: {payload.get('source', 'Unknown')}")
        print(f"Category: {payload.get('category', 'Unknown')}")
        print(f"Page: {payload.get('page_number', 'Unknown')}")
        print(f"Similarity Score: {result.score:.4f}")

        print("\nContent:")
        print(payload.get("content", "")[:1000])

        print("\n-----------------------------------")


# --------------------------------------------------
# 6. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to Qdrant...")

    client = QdrantClient(
        path=str(DB_PATH)
    )

    if not client.collection_exists(COLLECTION_NAME):

        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' does not exist."
        )

    print("Semantic search system is ready.")

    while True:

        query = input(
            "\nEnter your engineering question "
            "(type 'exit' to quit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        print("\nSearching research database...")

        results = semantic_search(
            query=query,
            model=model,
            client=client,
            top_k=TOP_K
        )

        display_results(results)

    client.close()


if __name__ == "__main__":
    main()