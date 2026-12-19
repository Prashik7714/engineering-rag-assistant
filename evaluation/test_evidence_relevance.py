from sentence_transformers import CrossEncoder


# --------------------------------------------------
# 1. LOAD EXISTING CROSS-ENCODER MODEL
# --------------------------------------------------

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading evidence relevance model...")

model = CrossEncoder(MODEL_NAME)

print("Model loaded successfully.")


# --------------------------------------------------
# 2. ENGINEERING CLAIMS
# --------------------------------------------------

test_cases = [

    {
        "claim": (
            "PCM cooling absorbs large quantities of heat "
            "during phase transitions and operates passively."
        ),

        "evidence": [

            {
                "source": 2,
                "text": "Air-cooling systems utilize fan-driven air flow to remove heat from the battery surface."
            },

            {
                "source": 2,
                "text": "Liquid cooling utilizes a coolant circulation system to leverage the high heat transfer capacity of liquids."
            },

            {
                "source": 3,
                "text": "PCM BTMS types are able to absorb large quantities of heat during its phase change cycle and are able to operate passively."
            },

            {
                "source": 3,
                "text": "The thermal conductivity of the system is low and the high latent heat capacity is only available at a narrow temperature range."
            }
        ]
    },

    {
        "claim": (
            "Air cooling requires less maintenance and "
            "is cheaper to install than liquid cooling."
        ),

        "evidence": [

            {
                "source": 1,
                "text": "Air cooling systems have good economic feasibility but may encounter challenges in efficiently dissipating heat."
            },

            {
                "source": 3,
                "text": "Air cooled systems have low energy requirements, require the least amount of maintenance and are cheap to install."
            },

            {
                "source": 3,
                "text": "Liquid cooled BTMS are costlier, heavier, and require much more maintenance."
            },

            {
                "source": 3,
                "text": "PCM BTMS types are able to absorb large quantities of heat during their phase change cycle."
            }
        ]
    },

    {
        "claim": (
            "Liquid cooling provides better heat transfer "
            "and more uniform temperature distribution than air cooling."
        ),

        "evidence": [

            {
                "source": 2,
                "text": "Air cooling has limited heat dissipation efficiency due to the low heat conduction performance of air."
            },

            {
                "source": 2,
                "text": "Liquid cooling utilizes a coolant circulation system to leverage the high heat transfer capacity of liquids."
            },

            {
                "source": 3,
                "text": "Liquid cooled BTMS have better heat transfer coefficients, higher specific heat capacities and more uniformed cooling distributions than air."
            },

            {
                "source": 3,
                "text": "PCM cooling systems are able to operate passively."
            }
        ]
    }

]


# --------------------------------------------------
# 3. RANK EVIDENCE SENTENCES
# --------------------------------------------------

print("\nEVIDENCE RELEVANCE EVALUATION")
print("=" * 70)

for test_number, test in enumerate(test_cases, start=1):

    claim = test["claim"]

    evidence = test["evidence"]

    pairs = [
        (claim, item["text"])
        for item in evidence
    ]

    scores = model.predict(pairs)

    ranked_results = sorted(
        zip(evidence, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    print(f"\nTEST {test_number}")
    print("Claim:", claim)

    print("\nRanked evidence:")

    for rank, (item, score) in enumerate(
        ranked_results,
        start=1
    ):

        print(f"\nRank: {rank}")
        print(f"Source: {item['source']}")
        print(f"Relevance score: {float(score):.4f}")
        print(f"Evidence: {item['text']}")

    print("\n" + "-" * 70)