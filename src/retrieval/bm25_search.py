import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    PROJECT_ROOT
    / "embeddings"
    / "document_metadata.json"
)

TOP_K = 5


# ==========================================
# 2. LOAD DOCUMENTS
# ==========================================

def load_documents():

    print("\nLoading research passages...")

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    print("Total passages loaded:", len(documents))

    return documents


# ==========================================
# 3. TOKENIZATION
# ==========================================

def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9]+(?:[.+/#_-][a-zA-Z0-9]+)*",
        text.lower()
    )


# ==========================================
# 4. BUILD BM25 INDEX
# ==========================================

def build_bm25_index(documents):

    print("\nBuilding BM25 index...")

    tokenized_documents = [

        tokenize(document["content"])

        for document in documents

    ]

    bm25 = BM25Okapi(tokenized_documents)

    print("BM25 index created successfully!")

    return bm25


# ==========================================
# 5. PERFORM BM25 SEARCH
# ==========================================

def bm25_search(query, documents, bm25, top_k=TOP_K):

    tokenized_query = tokenize(query)

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = scores.argsort()[::-1]

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        if score <= 0:
            continue

        results.append({

            "document": documents[index],

            "bm25_score": score

        })

        if len(results) == top_k:
            break

    return results


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

def display_results(results):

    print("\n===================================")
    print("BM25 SEARCH RESULTS")
    print("===================================")

    print("Retrieved passages:", len(results))

    for rank, result in enumerate(results, start=1):

        document = result["document"]

        print(f"\nRank: {rank}")

        print("Source:", document["source"])

        print("Category:", document["category"])

        print("Page:", document["page_number"])

        print(
            "BM25 Score:",
            round(result["bm25_score"], 4)
        )

        print("\nContent:")

        print(document["content"][:1000])

        print("\n-----------------------------------")


# ==========================================
# 7. MAIN APPLICATION
# ==========================================

def main():

    print("\nENGINEERING RAG BM25 SEARCH")

    documents = load_documents()

    bm25 = build_bm25_index(documents)

    while True:

        query = input(
            "\nEnter your engineering question "
            "(type 'exit' to quit): "
        )

        if query.strip().lower() == "exit":

            print("Closing application...")
            break

        if not query.strip():

            print("Please enter a valid question.")
            continue

        print("\nSearching research collection...")

        results = bm25_search(
            query,
            documents,
            bm25
        )

        display_results(results)


if __name__ == "__main__":

    main()