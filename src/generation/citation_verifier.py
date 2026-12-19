import re


def verify_citations(answer, retrieved_documents):

    # Map source IDs to their corresponding research documents
    available_sources = {}

    for index, document in enumerate(retrieved_documents, start=1):

        available_sources[index] = {
            "source": document.get("source", "Unknown"),
            "page_number": document.get("page_number", "Unknown")
        }

    # Split the answer into individual paragraphs/claims
    paragraphs = [
        paragraph.strip()
        for paragraph in answer.split("\n\n")
        if paragraph.strip()
    ]

    verified_sources = set()
    invalid_sources = set()
    uncited_claims = []
    evidence_gaps = []
    claim_reports = []

    for paragraph_number, paragraph in enumerate(paragraphs, start=1):

        citations = re.findall(
            r"\[SOURCE\s+(\d+)\]",
            paragraph,
            re.IGNORECASE
        )

        is_evidence_gap = "[EVIDENCE GAP]" in paragraph.upper()

        if is_evidence_gap:
            evidence_gaps.append(paragraph)

        if not citations and not is_evidence_gap:
            uncited_claims.append(paragraph)

        valid_ids = []
        invalid_ids = []

        for citation in citations:

            source_id = int(citation)

            if source_id in available_sources:
                valid_ids.append(source_id)
                verified_sources.add(source_id)

            else:
                invalid_ids.append(source_id)
                invalid_sources.add(source_id)

        claim_reports.append({
            "paragraph": paragraph_number,
            "valid_sources": sorted(set(valid_ids)),
            "invalid_sources": sorted(set(invalid_ids)),
            "has_citation": bool(citations),
            "evidence_gap": is_evidence_gap
        })

    return {
        "verified_sources": sorted(verified_sources),
        "invalid_sources": sorted(invalid_sources),
        "uncited_answer": not verified_sources and not invalid_sources,
        "uncited_claims": uncited_claims,
        "evidence_gaps": evidence_gaps,
        "claim_reports": claim_reports,
        "available_sources": available_sources
    }