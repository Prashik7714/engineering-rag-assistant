from src.verification.semantic_verifier import (
    load_semantic_model,
    verify_claim
)

print("Loading verification models...")
verifier = load_semantic_model()

test_cases = [

    {
        "name": "CASE 1 - Supporting Evidence",
        "claim": "Air cooling systems are inexpensive to install and require minimal maintenance.",
        "evidence": [
            {
                "source": "battery_thermal_management.pdf",
                "page_number": 19,
                "content": """
                Air cooled systems have low energy requirements,
                require the least amount of maintenance and are cheap to install.
                """
            }
        ],
        "expected": "SUPPORTED"
    },

    {
        "name": "CASE 2 - Contradictory Evidence",
        "claim": "Air cooling provides better heat transfer performance than liquid cooling.",
        "evidence": [
            {
                "source": "battery_thermal_management.pdf",
                "page_number": 20,
                "content": """
                Liquid cooled BTMS have better heat transfer coefficients,
                higher specific heat capacities and more uniform cooling
                distributions than air cooling systems.
                """
            }
        ],
        "expected": "CONTRADICTED"
    },

    {
        "name": "CASE 3 - Insufficient Evidence",
        "claim": "Air cooling systems increase the driving range of electric vehicles by 25 percent.",
        "evidence": [
            {
                "source": "battery_thermal_management.pdf",
                "page_number": 15,
                "content": """
                Air cooling systems use airflow to remove heat
                from electric vehicle battery packs.
                """
            }
        ],
        "expected": "INSUFFICIENT EVIDENCE"
    },

    {
        "name": "CASE 4 - Irrelevant Evidence",
        "claim": "PCM cooling absorbs heat during phase transitions.",
        "evidence": [
            {
                "source": "battery_thermal_management.pdf",
                "page_number": 12,
                "content": """
                Electric vehicle battery packs require appropriate
                electrical connections and mechanical protection.
                """
            }
        ],
        "expected": "INSUFFICIENT EVIDENCE"
    }
]


print("\nFOUR-CASE VERIFICATION EVALUATION")
print("=" * 75)

for index, case in enumerate(test_cases, start=1):

    print(f"\n{case['name']}")
    print("-" * 75)

    cited_sources = [
        (1, document)
        for document in case["evidence"]
    ]

    report = verify_claim(
        case["claim"],
        cited_sources,
        verifier
    )

    actual = report["overall_status"]
    expected = case["expected"]

    print("Claim:", case["claim"])
    print("Expected:", expected)
    print("Actual:", actual)

    if actual == expected:
        print("Test result: PASS")
    else:
        print("Test result: FAIL")

    for source in report["sources"]:

        print("\nSource status:", source["status"])

        print("Supporting evidence:")

        for item in source["supporting_evidence"]:
            print("-", item["evidence"])
            print("  Relevance:", item["relevance_score"])
            print("  NLI confidence:", item["confidence"])

        print("Contradicting evidence:")

        for item in source["contradicting_evidence"]:
            print("-", item["evidence"])
            print("  Relevance:", item["relevance_score"])
            print("  NLI confidence:", item["confidence"])