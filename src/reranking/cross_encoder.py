from sentence_transformers import CrossEncoder


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 5


# --------------------------------------------------
# LOAD CROSS-ENCODER
# --------------------------------------------------

def load_cross_encoder():

    print("Loading cross-encoder model...")

    model = CrossEncoder(MODEL_NAME)

    print("Cross-encoder loaded successfully.")

    return model


# --------------------------------------------------
# RERANK DOCUMENTS
# --------------------------------------------------

# --------------------------------------------------
# RERANK DOCUMENTS - IMPROVED VERSION
# --------------------------------------------------

def rerank_documents(
    query,
    documents,
    model,
    top_k=TOP_K,
    batch_size=16,
    max_per_source=2
):

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not documents:
        return []

    # --------------------------------------
    # STEP 1: VALIDATE AND REMOVE DUPLICATES
    # --------------------------------------

    valid_documents = []
    seen_content = set()

    for document in documents:

        content = document.get("content", "").strip()

        if not content:
            continue

        content_key = content.lower()

        if content_key in seen_content:
            continue

        seen_content.add(content_key)

        valid_documents.append(document)

    if not valid_documents:
        return []

    # --------------------------------------
    # STEP 2: CREATE QUERY-DOCUMENT PAIRS
    # --------------------------------------

    pairs = [
        (query.strip(), document["content"])
        for document in valid_documents
    ]

    # --------------------------------------
    # STEP 3: CROSS-ENCODER INFERENCE
    # --------------------------------------

    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False
    )

    # --------------------------------------
    # STEP 4: ASSIGN RELEVANCE SCORES
    # --------------------------------------

    ranked_results = []

    for document, score in zip(valid_documents, scores):

        ranked_results.append({
            "document": document,
            "reranking_score": float(score)
        })

    # --------------------------------------
    # STEP 5: SORT BY RELEVANCE
    # --------------------------------------

    ranked_results.sort(
        key=lambda item: item["reranking_score"],
        reverse=True
    )

    # --------------------------------------
    # STEP 6: CONTROL SOURCE DOMINANCE
    # --------------------------------------

    selected_results = []
    source_counts = {}

    for result in ranked_results:

        document = result["document"]

        source = document.get("source", "Unknown")

        current_count = source_counts.get(source, 0)

        if current_count >= max_per_source:
            continue

        selected_results.append(result)

        source_counts[source] = current_count + 1

        if len(selected_results) >= top_k:
            break

    return selected_results


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

def display_results(results):

    print("\n===================================")
    print("CROSS-ENCODER RERANKING RESULTS")
    print("===================================")

    print(f"Retrieved passages: {len(results)}")

    for rank, result in enumerate(results, start=1):

        document = result["document"]

        print(f"\nRank: {rank}")
        print(f"Source: {document['source']}")
        print(f"Category: {document['category']}")
        print(f"Page: {document['page_number']}")

        print(
            f"Reranking score: "
            f"{result['reranking_score']:.4f}"
        )

        print("\nContent:")
        print(document["content"][:1000])

        print("\n-----------------------------------")


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    from src.retrieval.semantic_search import (
        load_documents,
        semantic_search
    )

    from qdrant_client import QdrantClient
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]

    print("Loading research documents...")

    documents = load_documents()

    print("Loading embedding model...")

    from sentence_transformers import SentenceTransformer

    embedding_model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    print("Connecting to Qdrant...")

    client = QdrantClient(
        path=str(project_root / "vector_database")
    )

    reranking_model = load_cross_encoder()

    try:

        while True:

            query = input(
                "\nEnter your engineering question "
                "(type 'exit' to quit): "
            ).strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            print("\nRetrieving candidate passages...")

            search_results = semantic_search(
                query=query,
                model=embedding_model,
                client=client,
                top_k=20
            )

            candidate_documents = [
                result.payload
                for result in search_results
            ]

            print(
                f"Candidate passages retrieved: "
                f"{len(candidate_documents)}"
            )

            print("\nReranking candidate passages...")

            reranked_results = rerank_documents(
                query,
                candidate_documents,
                reranking_model,
                top_k=TOP_K
            )

            display_results(reranked_results)

    finally:
        client.close()


if __name__ == "__main__":
    main()