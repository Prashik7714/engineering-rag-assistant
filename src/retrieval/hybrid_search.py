import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = PROJECT_ROOT / "embeddings" / "document_metadata.json"
DB_PATH = PROJECT_ROOT / "vector_database"

COLLECTION_NAME = "engineering_knowledge"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

TOP_K = 5
RETRIEVAL_LIMIT = 10
RRF_K = 60


# --------------------------------------------------
# 2. LOAD DOCUMENTS
# --------------------------------------------------

def load_documents():

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    return documents


# --------------------------------------------------
# 3. TOKENIZATION FOR BM25
# --------------------------------------------------

def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9]+(?:[.+/#_-][a-zA-Z0-9]+)*",
        text.lower()
    )


# --------------------------------------------------
# 4. BUILD BM25 INDEX
# --------------------------------------------------

def build_bm25_index(documents):

    tokenized_documents = [
        tokenize(document["content"])
        for document in documents
    ]

    return BM25Okapi(tokenized_documents)


# --------------------------------------------------
# 5. SEMANTIC RETRIEVAL
# --------------------------------------------------

def semantic_search(query, model, client):

    query_text = (
        "Represent this sentence for searching relevant passages: "
        + query
    )

    query_vector = model.encode(
        query_text,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=RETRIEVAL_LIMIT,
        with_payload=True
    ).points

    return [
        str(result.payload["chunk_id"])
        for result in results
    ]


# --------------------------------------------------
# 6. BM25 RETRIEVAL
# --------------------------------------------------

def bm25_search(query, documents, bm25):

    tokenized_query = tokenize(query)

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        results.append(
            str(documents[index]["chunk_id"])
        )

        if len(results) == RETRIEVAL_LIMIT:
            break

    return results


# --------------------------------------------------
# 7. RECIPROCAL RANK FUSION
# --------------------------------------------------

def reciprocal_rank_fusion(rankings, k=RRF_K):

    scores = {}

    for ranking in rankings:

        for rank, chunk_id in enumerate(ranking, start=1):

            if chunk_id not in scores:
                scores[chunk_id] = 0.0

            scores[chunk_id] += 1 / (k + rank)

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

def display_results(results, document_lookup):

    print("\n===================================")
    print("HYBRID SEARCH RESULTS")
    print("===================================")

    print(f"Retrieved passages: {len(results)}")

    for rank, (chunk_id, score) in enumerate(results, start=1):

        document = document_lookup[chunk_id]

        print(f"\nRank: {rank}")
        print(f"Source: {document['source']}")
        print(f"Category: {document['category']}")
        print(f"Page: {document['page_number']}")
        print(f"RRF Score: {score:.6f}")

        print("\nContent:")
        print(document["content"][:1000])

        print("\n-----------------------------------")


# --------------------------------------------------
# 9. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("Loading engineering research collection...")

    documents = load_documents()

    document_lookup = {
        str(document["chunk_id"]): document
        for document in documents
    }

    print("Building BM25 index...")

    bm25 = build_bm25_index(documents)

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to Qdrant...")

    client = QdrantClient(path=str(DB_PATH))

    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError("Qdrant collection does not exist.")

    print("\nHybrid search system is ready.")

    while True:

        query = input(
            "\nEnter your engineering question "
            "(type 'exit' to quit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        print("\nSearching using semantic and BM25 retrieval...")

        semantic_results = semantic_search(
            query,
            model,
            client
        )

        bm25_results = bm25_search(
            query,
            documents,
            bm25
        )

        combined_results = reciprocal_rank_fusion(
            [semantic_results, bm25_results]
        )

        final_results = combined_results[:TOP_K]

        display_results(
            final_results,
            document_lookup
        )

    client.close()


if __name__ == "__main__":
    main()