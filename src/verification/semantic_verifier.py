import re
import torch

from transformers import pipeline
from sentence_transformers import CrossEncoder


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

RELEVANCE_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DEVICE = 0 if torch.cuda.is_available() else -1

MAX_LENGTH = 512

ENTAILMENT_THRESHOLD = 0.80
CONTRADICTION_THRESHOLD = 0.80

RELEVANCE_THRESHOLD = 0.0


# --------------------------------------------------
# 2. LOAD MODELS
# --------------------------------------------------

def load_semantic_model():

    print("Loading semantic verification model...")

    verifier = pipeline(
        task="text-classification",
        model=NLI_MODEL_NAME,
        device=DEVICE,
        truncation=True
    )

    print("Semantic verification model loaded.")

    print("Loading evidence relevance model...")

    relevance_model = CrossEncoder(
        RELEVANCE_MODEL_NAME,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evidence relevance model loaded.")

    return {
        "nli": verifier,
        "relevance": relevance_model
    }


# --------------------------------------------------
# 3. SPLIT PASSAGE INTO SENTENCES
# --------------------------------------------------

def split_into_sentences(text):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 20
    ]


# --------------------------------------------------
# 4. FILTER IRRELEVANT EVIDENCE
# --------------------------------------------------

def filter_relevant_evidence(claim, sentences, relevance_model):

    if not sentences:
        return []

    pairs = [
        (claim, sentence)
        for sentence in sentences
    ]

    scores = relevance_model.predict(pairs)

    relevant_evidence = []

    for sentence, score in zip(sentences, scores):

        score = float(score)

        if score >= RELEVANCE_THRESHOLD:

            relevant_evidence.append({
                "evidence": sentence,
                "relevance_score": round(score, 4)
            })

    return relevant_evidence


# --------------------------------------------------
# 5. VERIFY ONE CLAIM AGAINST ONE SENTENCE
# --------------------------------------------------

def verify_claim_against_passage(claim, passage, verifier):

    result = verifier(
        {
            "text": passage,
            "text_pair": claim
        },
        truncation=True,
        max_length=MAX_LENGTH
    )

    prediction = result if isinstance(result, dict) else result[0]

    label = prediction["label"].lower()
    score = float(prediction["score"])

    if "entail" in label and score >= ENTAILMENT_THRESHOLD:

        status = "SUPPORTED"

    elif "contrad" in label and score >= CONTRADICTION_THRESHOLD:

        status = "CONTRADICTED"

    else:

        status = "INSUFFICIENT EVIDENCE"

    return {
        "status": status,
        "predicted_label": prediction["label"],
        "confidence": round(score, 4)
    }


# --------------------------------------------------
# 6. VERIFY CLAIM AGAINST CITED SOURCES
# --------------------------------------------------

def verify_claim(claim, cited_sources, verifier):

    nli_model = verifier["nli"]
    relevance_model = verifier["relevance"]

    source_results = []

    for source_id, document in cited_sources:

        passage = document.get("content", "")

        if not passage.strip():
            continue

        sentences = split_into_sentences(passage)

        # First filter evidence using CrossEncoder
        relevant_evidence = filter_relevant_evidence(
            claim,
            sentences,
            relevance_model
        )

        sentence_results = []

        # Run NLI only on relevant evidence
        for item in relevant_evidence:

            sentence = item["evidence"]

            result = verify_claim_against_passage(
                claim,
                sentence,
                nli_model
            )

            sentence_results.append({
                "evidence": sentence,
                "relevance_score": item["relevance_score"],
                **result
            })

        supporting = [
            result for result in sentence_results
            if result["status"] == "SUPPORTED"
        ]

        contradicting = [
            result for result in sentence_results
            if result["status"] == "CONTRADICTED"
        ]

        if supporting and contradicting:

            source_status = "CONFLICTING EVIDENCE"

        elif supporting:

            source_status = "SUPPORTED"

        elif contradicting:

            source_status = "CONTRADICTED"

        else:

            source_status = "INSUFFICIENT EVIDENCE"

        source_results.append({

             "source_id": source_id,
             "source": document.get("source", "Unknown"),
             "page_number": document.get("page_number", "Unknown"),
             "status": source_status,

             "supporting_evidence": supporting,
             "contradicting_evidence": contradicting,

             "all_evaluated_evidence": sentence_results

})



    statuses = [
        result["status"]
        for result in source_results
    ]

    if "CONFLICTING EVIDENCE" in statuses:

        overall_status = "CONFLICTING EVIDENCE"

    elif "SUPPORTED" in statuses and "CONTRADICTED" in statuses:

        overall_status = "CONFLICTING EVIDENCE"

    elif "SUPPORTED" in statuses:

        overall_status = "SUPPORTED"

    elif "CONTRADICTED" in statuses:

        overall_status = "CONTRADICTED"

    else:

        overall_status = "INSUFFICIENT EVIDENCE"

    return {
        "claim": claim,
        "overall_status": overall_status,
        "sources": source_results
    }


# --------------------------------------------------
# 7. VERIFY COMPLETE ANSWER
# --------------------------------------------------

def semantic_verify_answer(answer, retrieved_documents, verifier):

    paragraphs = [
        paragraph.strip()
        for paragraph in answer.split("\n\n")
        if paragraph.strip()
    ]

    verification_reports = []

    for paragraph_number, paragraph in enumerate(
        paragraphs,
        start=1
    ):

        citations = re.findall(
            r"\[SOURCE\s+(\d+)\]",
            paragraph,
            re.IGNORECASE
        )

        claim = re.sub(
            r"\[SOURCE\s+\d+\]",
            "",
            paragraph,
            flags=re.IGNORECASE
        ).strip()

        if "[EVIDENCE GAP]" in paragraph.upper():

            verification_reports.append({
                "paragraph_number": paragraph_number,
                "claim": claim,
                "overall_status": "EVIDENCE GAP",
                "sources": []
            })

            continue

        if not citations:

            verification_reports.append({
                "paragraph_number": paragraph_number,
                "claim": claim,
                "overall_status": "UNCITED CLAIM",
                "sources": []
            })

            continue

        source_ids = sorted({
            int(citation)
            for citation in citations
        })

        cited_sources = []
        invalid_sources = []

        for source_id in source_ids:

            if 1 <= source_id <= len(retrieved_documents):

                cited_sources.append((
                    source_id,
                    retrieved_documents[source_id - 1]
                ))

            else:

                invalid_sources.append(source_id)

        report = verify_claim(
            claim,
            cited_sources,
            verifier
        )

        report["paragraph_number"] = paragraph_number
        report["invalid_sources"] = invalid_sources

        verification_reports.append(report)

    return verification_reports
