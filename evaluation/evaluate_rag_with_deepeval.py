
import json
from pathlib import Path

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric
)

from deepeval.test_case import LLMTestCase
from deepeval.models import OllamaModel

from src.generation.rag_pipeline import (
    initialise_system,
    retrieve_documents,
    rerank_retrieved_documents,
    generate_engineering_answer
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "retrieval_test_questions.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "deepeval_results.json"
)

MODEL_NAME = "qwen3:4b"
OLLAMA_HOST = "http://localhost:11434"


# ============================================================
# INITIALISE DEEPEVAL JUDGE
# ============================================================

evaluation_model = OllamaModel(
    model=MODEL_NAME,
    base_url=OLLAMA_HOST,
    temperature=0
)


# ============================================================
# LOAD BENCHMARK QUESTIONS
# ============================================================

def load_benchmark():

    with open(
        BENCHMARK_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# SAVE EVALUATION RESULTS
# ============================================================

def save_results(results):

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# DEFINE EVALUATION METRICS
# ============================================================

def initialise_metrics():

    return [
        AnswerRelevancyMetric(
            threshold=0.7,
            model=evaluation_model,
            async_mode=False
        ),

        FaithfulnessMetric(
            threshold=0.7,
            model=evaluation_model,
            async_mode=False
        ),

        ContextualRelevancyMetric(
            threshold=0.7,
            model=evaluation_model,
            async_mode=False
        )
    ]


# ============================================================
# RUN ACTUAL RAG PIPELINE
# ============================================================

def run_rag_evaluation():

    benchmark = load_benchmark()

    print("\n" + "=" * 70)
    print("ENGINEERING RAG ASSISTANT - DEEPEVAL EVALUATION")
    print("=" * 70)

    print(f"\nBenchmark questions: {len(benchmark)}")

    # Initialise the existing V1 pipeline once

    (
        documents,
        document_lookup,
        bm25,
        embedding_model,
        reranking_model,
        semantic_verifier,
        client
    ) = initialise_system()

    test_cases = []

    try:

        # ====================================================
        # STEP 1: GENERATE RAG TEST CASES
        # ====================================================

        for index, item in enumerate(benchmark, start=1):

            question = item["question"]

            print("\n" + "=" * 70)
            print(f"QUESTION {index}/{len(benchmark)}")
            print("=" * 70)

            print(f"\nQuestion: {question}")

            # ------------------------------------------------
            # HYBRID RETRIEVAL
            # ------------------------------------------------

            candidate_documents = retrieve_documents(
                question,
                documents,
                document_lookup,
                bm25,
                embedding_model,
                client
            )

            if not candidate_documents:

                print("No candidate passages found. Skipping.")
                continue

            # ------------------------------------------------
            # CROSS-ENCODER RERANKING
            # ------------------------------------------------

            final_documents = rerank_retrieved_documents(
                question,
                candidate_documents,
                reranking_model
            )

            if not final_documents:

                print("No final passages found. Skipping.")
                continue

            # ------------------------------------------------
            # GENERATE ANSWER
            # ------------------------------------------------

            answer = generate_engineering_answer(
                question,
                final_documents
            )

            # ------------------------------------------------
            # EXTRACT RETRIEVED CONTEXT
            # ------------------------------------------------

            retrieved_context = [
                document.get("content", "")
                for document in final_documents
                if document.get("content", "").strip()
            ]

            if not answer or not answer.strip():

                print("Empty answer generated. Skipping.")
                continue

            if not retrieved_context:

                print("No retrieved context available. Skipping.")
                continue

            # ------------------------------------------------
            # CREATE DEEPEVAL TEST CASE
            # ------------------------------------------------

            test_case = LLMTestCase(
                input=question,
                actual_output=answer,
                retrieval_context=retrieved_context
            )

            test_cases.append(test_case)

            print("\nRAG answer generated successfully.")
            print(f"Retrieved passages: {len(retrieved_context)}")

        # ====================================================
        # STEP 2: INITIALISE METRICS
        # ====================================================

        if not test_cases:

            raise RuntimeError(
                "No valid RAG test cases were generated."
            )

        metrics = initialise_metrics()

        print("\n" + "=" * 70)
        print("STARTING SEQUENTIAL DEEPEVAL EVALUATION")
        print("=" * 70)

        results = []

        # ====================================================
        # STEP 3: EVALUATE EACH QUESTION
        # ====================================================

        for index, test_case in enumerate(test_cases, start=1):

            print("\n" + "-" * 70)
            print(f"Evaluating question {index}/{len(test_cases)}")
            print(f"Question: {test_case.input}")
            print("-" * 70)

            for metric in metrics:

                metric_name = metric.__class__.__name__

                print(f"\nRunning {metric_name}...")

                try:

                    # Synchronous metric execution
                    metric.measure(test_case)

                    score = metric.score
                    passed = metric.is_successful()
                    reason = metric.reason

                    result = {
                        "question_number": index,
                        "question": test_case.input,
                        "metric": metric_name,
                        "score": score,
                        "passed": passed,
                        "reason": reason,
                        "status": "completed"
                    }

                    print(f"Score: {score}")
                    print(f"Passed: {passed}")

                except Exception as error:

                    print(f"ERROR in {metric_name}: {error}")

                    result = {
                        "question_number": index,
                        "question": test_case.input,
                        "metric": metric_name,
                        "score": None,
                        "passed": False,
                        "reason": str(error),
                        "status": "failed"
                    }

                # Save after EVERY metric
                results.append(result)
                save_results(results)

        # ====================================================
        # STEP 4: FINAL SUMMARY
        # ====================================================

        successful = sum(
            1 for result in results
            if result["status"] == "completed"
        )

        failed = sum(
            1 for result in results
            if result["status"] == "failed"
        )

        print("\n" + "=" * 70)
        print("DEEPEVAL EVALUATION COMPLETED")
        print("=" * 70)

        print(f"Total evaluations: {len(results)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")

        print(f"\nResults saved to:\n{OUTPUT_PATH}")

    finally:

        client.close()


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_rag_evaluation()
