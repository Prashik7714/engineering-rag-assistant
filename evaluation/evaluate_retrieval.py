import json
from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from src.retrieval.bm25_search import (
    load_documents,
    build_bm25_index,
    bm25_search
)

from src.retrieval.semantic_search import semantic_search

from src.retrieval.hybrid_search import (
    reciprocal_rank_fusion
)

from src.reranking.cross_encoder import (
    load_cross_encoder,
    rerank_documents
)


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "retrieval_test_questions.json"
)

DB_PATH = PROJECT_ROOT / "vector_database"

COLLECTION_NAME = "engineering_knowledge"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

TOP_K = 5
RETRIEVAL_LIMIT = 10

METHODS = [
    "Semantic",
    "BM25",
    "Hybrid",
    "Hybrid + Cross-Encoder"
]


# ==================================================
# 2. SOURCE-LEVEL GROUND TRUTH
# ==================================================

def normalise_source(source):

    return Path(source).name.strip().lower()


def get_ranked_unique_sources(ranking, document_lookup):

    """
    Converts chunk rankings into unique source rankings.

    The first occurrence of a PDF determines its rank.
    """

    unique_sources = []
    seen_sources = set()

    for chunk_id in ranking:

        document = document_lookup.get(str(chunk_id))

        if document is None:
            continue

        source = normalise_source(
            document.get("source", "")
        )

        if not source or source in seen_sources:
            continue

        seen_sources.add(source)
        unique_sources.append(source)

    return unique_sources


# ==================================================
# 3. EVALUATION METRICS
# ==================================================

def calculate_metrics(ranked_sources, relevant_sources):

    relevant_sources = {
        normalise_source(source)
        for source in relevant_sources
    }

    retrieved = ranked_sources[:TOP_K]

    relevant_count = sum(
        source in relevant_sources
        for source in retrieved
    )

    precision = (
        relevant_count / TOP_K
        if TOP_K > 0 else 0.0
    )

    recall_5 = (
        relevant_count / len(relevant_sources)
        if relevant_sources else 0.0
    )

    recall_10 = (
        len(
            set(ranked_sources[:10]).intersection(
                relevant_sources
            )
        ) / len(relevant_sources)
        if relevant_sources else 0.0
    )

    # Mean Reciprocal Rank

    reciprocal_rank = 0.0

    for rank, source in enumerate(
        ranked_sources,
        start=1
    ):

        if source in relevant_sources:

            reciprocal_rank = 1.0 / rank
            break

    # nDCG@5

    dcg = 0.0

    for rank, source in enumerate(
        retrieved,
        start=1
    ):

        relevance = 1 if source in relevant_sources else 0

        dcg += relevance / np.log2(rank + 1)

    ideal_relevant = min(
        len(relevant_sources),
        TOP_K
    )

    idcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    ndcg = dcg / idcg if idcg > 0 else 0.0

    source_coverage = (
        len(
            set(ranked_sources[:10]).intersection(
                relevant_sources
            )
        )
    )

    return {
        "precision@5": precision,
        "recall@5": recall_5,
        "recall@10": recall_10,
        "mrr": reciprocal_rank,
        "ndcg@5": ndcg,
        "source_coverage": source_coverage
    }


# ==================================================
# 4. DOCUMENT LOOKUP
# ==================================================

def build_document_lookup(documents):

    return {
        str(document["chunk_id"]): document
        for document in documents
    }


# ==================================================
# 5. RETRIEVAL METHODS
# ==================================================

def perform_semantic_search(
    query,
    embedding_model,
    client
):

    results = semantic_search(
        query=query,
        model=embedding_model,
        client=client,
        top_k=RETRIEVAL_LIMIT
    )

    return [
        str(result.payload["chunk_id"])
        for result in results
        if result.payload and "chunk_id" in result.payload
    ]


def perform_bm25_search(
    query,
    documents,
    bm25
):

    results = bm25_search(
        query,
        documents,
        bm25,
        top_k=RETRIEVAL_LIMIT
    )

    return [
        str(result["document"]["chunk_id"])
        for result in results
    ]


# ==================================================
# 5.1 HYBRID SEARCH WITH RRF DIAGNOSTICS
# ==================================================

def perform_hybrid_search(
    query,
    embedding_model,
    client,
    documents,
    bm25
):

    # ----------------------------------------------
    # A. Semantic retrieval
    # ----------------------------------------------

    semantic_ids = perform_semantic_search(
        query,
        embedding_model,
        client
    )

    # ----------------------------------------------
    # B. BM25 retrieval
    # ----------------------------------------------

    bm25_ids = perform_bm25_search(
        query,
        documents,
        bm25
    )

    # ----------------------------------------------
    # C. Reciprocal Rank Fusion
    # ----------------------------------------------

    fused_results = reciprocal_rank_fusion(
        [
            semantic_ids,
            bm25_ids
        ]
    )

    # ----------------------------------------------
    # D. RRF CONTRIBUTION DIAGNOSTIC
    # ----------------------------------------------

    if "battery management system" in query.lower():

        print("\n")
        print("=" * 90)
        print("RRF CONTRIBUTION ANALYSIS")
        print("=" * 90)

        # Create rank lookup dictionaries

        semantic_rank = {
            chunk_id: rank
            for rank, chunk_id in enumerate(
                semantic_ids,
                start=1
            )
        }

        bm25_rank = {
            chunk_id: rank
            for rank, chunk_id in enumerate(
                bm25_ids,
                start=1
            )
        }

        # Create document lookup once.
        # This avoids scanning all documents repeatedly.

        document_lookup = {
            str(document["chunk_id"]): document
            for document in documents
        }

        print("\nIndividual retriever results:")
        print(f"Semantic candidates: {len(semantic_ids)}")
        print(f"BM25 candidates: {len(bm25_ids)}")
        print(f"Fused candidates: {len(fused_results)}")

        print("\n" + "-" * 90)

        # Inspect every fused candidate

        for fused_rank, (chunk_id, score) in enumerate(
            fused_results,
            start=1
        ):

            chunk_id = str(chunk_id)

            document = document_lookup.get(chunk_id)

            if document is None:
                continue

            sem_rank = semantic_rank.get(
                chunk_id,
                "-"
            )

            lexical_rank = bm25_rank.get(
                chunk_id,
                "-"
            )

            print(
                f"\nFused rank: {fused_rank}"
            )

            print(
                f"Chunk ID: {chunk_id}"
            )

            print(
                f"Semantic rank: {sem_rank}"
            )

            print(
                f"BM25 rank: {lexical_rank}"
            )

            print(
                f"RRF score: {score:.8f}"
            )

            print(
                f"Source: {document.get('source', 'Unknown')}"
            )

            print(
                f"Page: {document.get('page_number', 'Unknown')}"
            )

            print(
                "Content:"
            )

            print(
                document.get("content", "")[:250]
            )

            print("-" * 90)

        print("\nEND OF RRF CONTRIBUTION ANALYSIS")
        print("=" * 90)

    # ----------------------------------------------
    # E. Return top fused candidates
    # ----------------------------------------------

    return [
        str(chunk_id)
        for chunk_id, score in fused_results[:RETRIEVAL_LIMIT]
    ]


# ==================================================
# 5.2 CROSS-ENCODER RERANKING
# ==================================================

def perform_cross_encoder_reranking(
    query,
    hybrid_ids,
    document_lookup,
    cross_encoder
):

    candidate_documents = []

    for chunk_id in hybrid_ids:

        document = document_lookup.get(str(chunk_id))

        if document is not None:
            candidate_documents.append(document)

    reranked_results = rerank_documents(
        query=query,
        documents=candidate_documents,
        model=cross_encoder,
        top_k=RETRIEVAL_LIMIT
    )

    return [
        str(result["document"]["chunk_id"])
        for result in reranked_results
    ]


# ==================================================
# 6. EVALUATE ONE QUESTION
# ==================================================

def evaluate_question(
    item,
    documents,
    document_lookup,
    bm25,
    embedding_model,
    client,
    cross_encoder
):

    query = item["question"]

    relevant_sources = item["relevant_sources"]

    print("\n" + "=" * 75)
    print("QUESTION:", query)
    print("=" * 75)

    # ----------------------------------------------
    # A. Semantic
    # ----------------------------------------------

    semantic_ids = perform_semantic_search(
        query,
        embedding_model,
        client
    )

    # ----------------------------------------------
    # B. BM25
    # ----------------------------------------------

    bm25_ids = perform_bm25_search(
        query,
        documents,
        bm25
    )

    # ----------------------------------------------
    # C. Hybrid
    # ----------------------------------------------

    hybrid_ids = perform_hybrid_search(
        query,
        embedding_model,
        client,
        documents,
        bm25
    )

    # ----------------------------------------------
    # D. Hybrid + Cross-Encoder
    # ----------------------------------------------

    reranked_ids = perform_cross_encoder_reranking(
        query,
        hybrid_ids,
        document_lookup,
        cross_encoder
    )

    rankings = {
        "Semantic": semantic_ids,
        "BM25": bm25_ids,
        "Hybrid": hybrid_ids,
        "Hybrid + Cross-Encoder": reranked_ids
    }

    question_results = {}

    for method, ranking in rankings.items():

        ranked_sources = get_ranked_unique_sources(
            ranking,
            document_lookup
        )

        metrics = calculate_metrics(
            ranked_sources,
            relevant_sources
        )

        question_results[method] = metrics

        print(f"\n{method}")

        for metric, value in metrics.items():

            if metric == "source_coverage":

                print(f"{metric}: {value}")

            else:

                print(f"{metric}: {value:.3f}")

        print("Retrieved sources:")

        for rank, source in enumerate(
            ranked_sources[:10],
            start=1
        ):

            print(f"  {rank}. {source}")

    return question_results


# ==================================================
# 7. FINAL RESULTS
# ==================================================

def display_final_results(totals, evaluated_questions):

    print("\n" + "=" * 90)
    print("FINAL RETRIEVAL BENCHMARK")
    print("=" * 90)

    metrics = [
        "precision@5",
        "recall@5",
        "recall@10",
        "mrr",
        "ndcg@5",
        "source_coverage"
    ]

    print(
        f"\n{'Method':<27}",
        end=""
    )

    for metric in metrics:

        print(f"{metric:>13}", end="")

    print("\n" + "-" * 105)

    for method in METHODS:

        print(f"{method:<27}", end="")

        for metric in metrics:

            average = (
                totals[method][metric] / evaluated_questions
            )

            if metric == "source_coverage":

                print(f"{average:>13.2f}", end="")

            else:

                print(f"{average:>13.3f}", end="")

        print()

    print("\n" + "=" * 90)


# ==================================================
# 8. MAIN EVALUATION
# ==================================================

def main():

    print("\nENGINEERING RAG RETRIEVAL BENCHMARK")

    # ----------------------------------------------
    # Load questions
    # ----------------------------------------------

    with open(
        QUESTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        questions = json.load(file)

    labelled_questions = [
        item for item in questions
        if item.get("relevant_sources")
    ]

    print(
        f"\nTotal questions: {len(questions)}"
    )

    print(
        f"Labelled questions: {len(labelled_questions)}"
    )

    print(
        f"Skipped questions: "
        f"{len(questions) - len(labelled_questions)}"
    )

    if not labelled_questions:

        raise RuntimeError(
            "No labelled evaluation questions found."
        )

    # ----------------------------------------------
    # Load documents
    # ----------------------------------------------

    print("\nLoading research passages...")

    documents = load_documents()

    print(
        f"Total passages loaded: {len(documents)}"
    )

    document_lookup = build_document_lookup(documents)

    # ----------------------------------------------
    # Build BM25
    # ----------------------------------------------

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(documents)

    print("BM25 index created successfully!")

    # ----------------------------------------------
    # Load embedding model
    # ----------------------------------------------

    print("\nLoading BGE embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    # ----------------------------------------------
    # Load cross encoder
    # ----------------------------------------------

    print("\nLoading cross-encoder model...")

    cross_encoder = load_cross_encoder()

    # ----------------------------------------------
    # Connect to Qdrant
    # ----------------------------------------------

    print("\nConnecting to Qdrant...")

    client = QdrantClient(
        path=str(DB_PATH)
    )

    if not client.collection_exists(COLLECTION_NAME):

        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' not found."
        )

    # ----------------------------------------------
    # Initialize metric totals
    # ----------------------------------------------

    totals = {
        method: {
            "precision@5": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr": 0.0,
            "ndcg@5": 0.0,
            "source_coverage": 0.0
        }
        for method in METHODS
    }

    evaluated_questions = 0

    # ----------------------------------------------
    # Run evaluation
    # ----------------------------------------------

    try:

        for item in labelled_questions:

            question_results = evaluate_question(
                item,
                documents,
                document_lookup,
                bm25,
                embedding_model,
                client,
                cross_encoder
            )

            for method, metrics in question_results.items():

                for metric, value in metrics.items():

                    totals[method][metric] += value

            evaluated_questions += 1

    finally:

        client.close()

    # ----------------------------------------------
    # Display final benchmark
    # ----------------------------------------------

    display_final_results(
        totals,
        evaluated_questions
    )


# ==================================================
# 9. EXECUTION
# ==================================================

if __name__ == "__main__":

    main()