from src.verification.semantic_verifier import (
    load_semantic_model,
    verify_claim
)


def main():

    verifier = load_semantic_model()

    claim = (
        "Air cooling systems have low energy requirements, "
        "require minimal maintenance and are inexpensive to install."
    )

    document = {
        "source": "Review-of-battery-thermal-management-systems_2024.pdf",
        "page_number": 19,
        "content": """
        Air cooled systems have low energy requirements,
        require the least amount of maintenance and are cheap to install.
        However, they do not provide sufficient cooling efficiencies
        for battery packs with high thermal loads.
        """
    }

    print("\nSENTENCE-LEVEL VERIFICATION TEST")
    print("=" * 65)

    report = verify_claim(
        claim,
        [(3, document)],
        verifier
    )

    print("\nClaim:", report["claim"])
    print("Overall status:", report["overall_status"])

    for source in report["sources"]:

        print("\nSource:", source["source"])
        print("Page:", source["page_number"])
        print("Status:", source["status"])

        print("\nSupporting evidence:")

        for evidence in source["supporting_evidence"]:
            print("-", evidence["evidence"])
            print("  Confidence:", evidence["confidence"])

        print("\nContradicting evidence:")

        for evidence in source["contradicting_evidence"]:
            print("-", evidence["evidence"])


if __name__ == "__main__":
    main()