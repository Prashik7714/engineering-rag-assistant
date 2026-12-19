
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from src.generation.citation_verifier import verify_citations
from src.verification.semantic_verifier import (
    load_semantic_model,
    semantic_verify_answer
)
# Retrieval components
from src.retrieval.hybrid_search import (
    load_documents,
    build_bm25_index,
    semantic_search,
    bm25_search,
    reciprocal_rank_fusion
)

# Reranking component
from src.reranking.cross_encoder import rerank_documents

# Generation components
from src.generation.llm_generator import (
    build_rag_prompt,
    generate_response
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "vector_database"

COLLECTION_NAME = "engineering_knowledge"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

RERANKING_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVAL_LIMIT = 20

FINAL_TOP_K = 5

# --------------------------------------------------
# FILTER BIBLIOGRAPHY PASSAGES
# --------------------------------------------------

import re


def is_reference_passage(document):

    content = document.get("content", "")

    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
    ]

    if not lines:
        return True

    reference_lines = sum(
        bool(re.match(r"^\[\d+\]", line))
        for line in lines
    )

    reference_ratio = reference_lines / len(lines)

    # Detect passages dominated by numbered references
    if reference_ratio >= 0.30:
        return True

    return False

# --------------------------------------------------
# FILTER IRRELEVANT ENGINEERING DOMAINS
# --------------------------------------------------

def is_battery_relevant(document):

    content = document.get("content", "").lower()

    source = document.get("source", "").lower()

    # Exclude the identified photovoltaic cooling paper
    if "emerging-trends-in-cooling-technologies" in source:
        return False

    battery_keywords = [
        "battery",
        "batteries",
        "lithium-ion",
        "lithium ion",
        "battery pack",
        "battery cell",
        "electric vehicle",
        "ev battery",
        "thermal runaway",
        "battery thermal management"
    ]

    return any(
        keyword in content
        for keyword in battery_keywords
    )
# --------------------------------------------------
# 2. INITIALISE SYSTEM
# --------------------------------------------------

def initialise_system():

    print("\nInitialising Engineering RAG Assistant...")

    # Load research documents
    print("\nLoading research collection...")

    documents = load_documents()

    print(f"Loaded {len(documents)} research passages.")

    # Create document lookup
    document_lookup = {
        str(document["chunk_id"]): document
        for document in documents
    }

    # Build BM25 index
    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(documents)

    print("BM25 index ready.")

    # Load embedding model
    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    # Load cross-encoder
    print("\nLoading cross-encoder...")

    reranking_model = CrossEncoder(
        RERANKING_MODEL
    )
    # Load semantic verification model
    print("\nLoading semantic verification model...")

    semantic_verifier = load_semantic_model()
    # Connect to Qdrant
    print("\nConnecting to Qdrant...")

    client = QdrantClient(
        path=str(DB_PATH)
    )

    if not client.collection_exists(COLLECTION_NAME):

        raise RuntimeError(
            "Qdrant collection does not exist."
        )

    print("\nEngineering RAG Assistant is ready.")

    return (
    documents,
    document_lookup,
    bm25,
    embedding_model,
    reranking_model,
    semantic_verifier,
    client
)


# --------------------------------------------------
# 3. HYBRID RETRIEVAL
# --------------------------------------------------

def retrieve_documents(
    query,
    documents,
    document_lookup,
    bm25,
    embedding_model,
    client
):

    print("\n[1/4] Performing hybrid retrieval...")

    # STEP 1: Semantic retrieval
    semantic_ids = semantic_search(
        query,
        embedding_model,
        client
    )

    print(f"Semantic results: {len(semantic_ids)}")

    # STEP 2: BM25 retrieval
    bm25_ids = bm25_search(
        query,
        documents,
        bm25
    )

    print(f"BM25 results: {len(bm25_ids)}")

    # STEP 3: Reciprocal Rank Fusion
    fused_results = reciprocal_rank_fusion(
        [
            semantic_ids,
            bm25_ids
        ]
    )

    print(f"Fused results: {len(fused_results)}")

    # STEP 4: Retrieve candidate documents
    candidate_documents = []
    seen_chunk_ids = set()

    for chunk_id, score in fused_results[:RETRIEVAL_LIMIT]:

        chunk_id = str(chunk_id)

        # Avoid duplicate passages
        if chunk_id in seen_chunk_ids:
            continue

        document = document_lookup.get(chunk_id)

        if document is None:
            continue

        # Remove bibliography/reference passages
        if is_reference_passage(document):
            continue

        seen_chunk_ids.add(chunk_id)

        candidate_documents.append(document)

    print(
        f"\nCandidates after bibliography filtering: "
        f"{len(candidate_documents)}"
    )

    print(
        f"Hybrid retrieval produced "
        f"{len(candidate_documents)} candidate passages."
    )

    return candidate_documents

# --------------------------------------------------
# 4. CROSS-ENCODER RERANKING
# --------------------------------------------------

def rerank_retrieved_documents(
    query,
    candidate_documents,
    reranking_model
):

    print("\n[2/4] Performing cross-encoder reranking...")

    reranked_results = rerank_documents(
        query,
        candidate_documents,
        reranking_model,
        top_k=FINAL_TOP_K
    )

    print("\nSELECTED RESEARCH EVIDENCE")
    print("=" * 65)

    for index, result in enumerate(reranked_results, start=1):

        document = result["document"]

        print(f"\nSource {index}")
        print(f"PDF: {document.get('source')}")
        print(f"Page: {document.get('page_number')}")
        print(f"Category: {document.get('category')}")
        print(f"Reranking score: {result['reranking_score']:.4f}")

        print("\nPassage:")
        print(document.get("content", "")[:1200])

        print("-" * 65)

    final_documents = [
        result["document"]
        for result in reranked_results
    ]

    print(f"\nSelected {len(final_documents)} relevant passages.")

    return final_documents

    print("\n[2/4] Performing cross-encoder reranking...")

    reranked_results = rerank_documents(
        query,
        candidate_documents,
        reranking_model,
        top_k=FINAL_TOP_K
    )

    final_documents = [
        result["document"]
        for result in reranked_results
    ]

    print(
        f"Selected {len(final_documents)} relevant passages."
    )

    return final_documents


# --------------------------------------------------
# 5. LLM GENERATION
# --------------------------------------------------

def generate_engineering_answer(query, retrieved_documents):

    prompt = build_rag_prompt(query, retrieved_documents)

    answer = generate_response(
        prompt,
        number_of_sources=len(retrieved_documents)
    )

    return answer


# --------------------------------------------------
# 6. DISPLAY FINAL ANSWER
# --------------------------------------------------

def display_answer(answer, retrieved_documents):

    print("\n")
    print("=" * 65)
    print("ENGINEERING RESEARCH ASSISTANT")
    print("=" * 65)

    print("\nGENERATED ANSWER\n")

    print(answer)

    print("\n")
    print("=" * 65)
    print("RESEARCH SOURCES USED")
    print("=" * 65)

    for index, document in enumerate(retrieved_documents, start=1):

        print(f"\n[SOURCE {index}]")

        print(f"PDF: {document.get('source', 'Unknown')}")
        print(f"Page: {document.get('page_number', 'Unknown')}")
        print(f"Category: {document.get('category', 'Unknown')}")

    print("\n" + "=" * 65)


# --------------------------------------------------
# 7. MAIN APPLICATION
# --------------------------------------------------

def main():

    (
        documents,
        document_lookup,
        bm25,
        embedding_model,
        reranking_model,
        semantic_verifier,
        client
    ) = initialise_system()

    try:

        while True:

            query = input(
                "\nEnter your engineering question "
                "(type 'exit' to quit): "
            ).strip()

            if query.lower() == "exit":

                print("\nClosing Engineering RAG Assistant...")
                break

            if not query:
                continue

            # --------------------------------------
            # STEP 1: HYBRID RETRIEVAL
            # --------------------------------------

            candidate_documents = retrieve_documents(
                query,
                documents,
                document_lookup,
                bm25,
                embedding_model,
                client
            )

            if not candidate_documents:

                print("\nNo relevant research passages found.")
                continue

            # --------------------------------------
            # STEP 2: CROSS-ENCODER RERANKING
            # --------------------------------------

            final_documents = rerank_retrieved_documents(
                query,
                candidate_documents,
                reranking_model
            )

            if not final_documents:

                print("\nReranking returned no passages.")
                continue

            # --------------------------------------
            # STEP 3: LLM GENERATION
            # --------------------------------------

            answer = generate_engineering_answer(
                query,
                final_documents
            )

            # --------------------------------------
            # STEP 4: CITATION VERIFICATION
            # --------------------------------------

            citation_report = verify_citations(
                answer,
                final_documents
            )

            # --------------------------------------
            # STEP 5: SEMANTIC VERIFICATION
            # --------------------------------------

            semantic_report = semantic_verify_answer(
                answer,
                final_documents,
                semantic_verifier
            )

            print(
                "\n========== SEMANTIC CITATION VERIFICATION =========="
            )

            for report in semantic_report:

                print(
                    f"\nParagraph: {report['paragraph_number']}"
                )

                print(f"Claim: {report['claim']}")

                print(
                    f"Overall status: {report['overall_status']}"
                )

                for source in report["sources"]:

                    print(
                        f"\nSource ID: {source['source_id']}"
                    )

                    print(f"PDF: {source['source']}")
                    print(f"Page: {source['page_number']}")
                    print(f"Status: {source['status']}")

                    # Supporting evidence
                    print("\nSupporting evidence:")

                    for evidence in source["supporting_evidence"]:

                        print(f"- {evidence['evidence']}")

                        print(
                            f"  Relevance score: "
                            f"{evidence['relevance_score']}"
                        )

                        print(
                            f"  NLI label: "
                            f"{evidence['predicted_label']}"
                        )

                        print(
                            f"  NLI confidence: "
                            f"{evidence['confidence']}"
                        )

                    # All evaluated evidence
                    print("\nAll evaluated evidence:")

                    for evidence in source["all_evaluated_evidence"]:

                        print(f"- {evidence['evidence']}")

                        print(
                            f"  Status: {evidence['status']}"
                        )

                        print(
                            f"  Relevance score: "
                            f"{evidence['relevance_score']}"
                        )

                        print(
                            f"  NLI label: "
                            f"{evidence['predicted_label']}"
                        )

                        print(
                            f"  NLI confidence: "
                            f"{evidence['confidence']}"
                        )

                    # Contradicting evidence
                    print("\nContradicting evidence:")

                    for evidence in source["contradicting_evidence"]:

                        print(f"- {evidence['evidence']}")

                        print(
                            f"  Relevance score: "
                            f"{evidence['relevance_score']}"
                        )

                        print(
                            f"  NLI label: "
                            f"{evidence['predicted_label']}"
                        )

                        print(
                            f"  NLI confidence: "
                            f"{evidence['confidence']}"
                        )

                print("-" * 60)

            # --------------------------------------
            # STEP 6: DISPLAY CITATION REPORT
            # --------------------------------------

            print("\n========== CITATION VERIFICATION ==========")

            print(
                "Verified sources:",
                citation_report["verified_sources"]
            )

            print(
                "Invalid sources:",
                citation_report["invalid_sources"]
            )

            if citation_report["uncited_claims"]:

                print("\nWARNING: Uncited claims detected:")

                for claim in citation_report["uncited_claims"]:

                    print("-", claim)

            if citation_report["evidence_gaps"]:

                print("\nEvidence gaps:")

                for gap in citation_report["evidence_gaps"]:

                    print("-", gap)

            print("\nParagraph-level verification:")

            for report in citation_report["claim_reports"]:

                print(report)

            # --------------------------------------
            # STEP 7: DISPLAY FINAL ANSWER
            # --------------------------------------

            display_answer(
                answer,
                final_documents
            )

    finally:

        client.close()


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    main()