import json
import ollama


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen3:8b"

OLLAMA_HOST = "http://127.0.0.1:11434"

MAX_TOKENS = 4096

client = ollama.Client(host=OLLAMA_HOST)


# ============================================================
# STRUCTURED OUTPUT SCHEMA
# ============================================================

ENGINEERING_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "engineering_domain": {
            "type": "string"
        },
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string"
                    },
                    "text": {
                        "type": "string"
                    },
                    "sources": {
                        "type": "array",
                        "items": {
                            "type": "integer"
                        }
                    }
                },
                "required": [
                    "section",
                    "text",
                    "sources"
                ]
            }
        },
        "limitations": {
            "type": "array",
            "items": {
                "type": "string"
            }
        }
    },
    "required": [
        "engineering_domain",
        "claims",
        "limitations"
    ]
}


# ============================================================
# BUILD ENGINEERING CONTEXT
# ============================================================

def build_engineering_context(retrieved_documents):

    context = []

    for index, document in enumerate(retrieved_documents, start=1):

        source = document.get("source", "Unknown source")

        page = document.get("page", "Unknown page")

        category = document.get("category", "Unknown category")

        content = document.get("content", "").strip()

        context.append(
            f"""
[SOURCE {index}]

Document: {source}
Page: {page}
Category: {category}

Evidence:
{content}
"""
        )

    return "\n\n".join(context)


# ============================================================
# BUILD RAG PROMPT
# ============================================================

def build_rag_prompt(query, retrieved_documents):

    engineering_context = build_engineering_context(
        retrieved_documents
    )

    prompt = f"""
You are an expert engineering research assistant.

Your responsibility is to answer engineering questions
using the research evidence provided in the context.

USER QUESTION:

{query}


RETRIEVED ENGINEERING RESEARCH:

{engineering_context}


INSTRUCTIONS:

1. EVIDENCE-BASED ANSWERS

Use the retrieved research passages as your primary
and exclusive evidence for factual engineering claims.

Do not invent technical facts.

Do not introduce unsupported external knowledge.


2. TECHNICAL EXPLANATION

Explain engineering concepts accurately.

Where supported by evidence, include:

- Operating principles
- Engineering mechanisms
- System architecture
- Advantages
- Limitations
- Performance characteristics
- Technical differences
- Engineering applications


3. CLAIM-LEVEL CITATIONS

Every factual engineering claim must have supporting
source IDs.

Use only source numbers provided in the context.

A claim may cite multiple sources.

Never invent source IDs.

If evidence does not support a requested claim,
identify that limitation rather than presenting
an unsupported statement as fact.


4. EVIDENCE LIMITATIONS

Identify important information that is missing
from the retrieved passages.

Do not assume that missing evidence means a
technology lacks a particular characteristic.

Distinguish between:

- Supported information
- Information not established by the research
- Conclusions that cannot be drawn


5. ENGINEERING PRECISION

Use correct technical terminology.

Preserve distinctions between different
engineering concepts and technologies.

Avoid vague statements and unnecessary repetition.

Do not exaggerate comparative performance.

Do not claim that one technology is superior
unless the retrieved evidence supports that comparison.


6. OUTPUT REQUIREMENTS

Return the answer using the required JSON schema.

Each claim must contain:

- section: engineering topic or subsection
- text: one technically meaningful claim or explanation
- sources: supporting source numbers

Use an empty sources list when the evidence
does not support the statement.

Do not include Markdown.

Do not include text outside the JSON structure.
"""

    return prompt


# ============================================================
# GENERATE RESPONSE USING QWEN3
# ============================================================

def generate_response(prompt, number_of_sources):

    if not isinstance(prompt, str) or not prompt.strip():

        raise ValueError("The generation prompt is empty.")

    if number_of_sources < 0:

        raise ValueError("number_of_sources cannot be negative.")

    print("\n[LLM] Generating engineering answer with Qwen3 8B...")

    try:

        response = client.chat(

            model=MODEL_NAME,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            format=ENGINEERING_RESPONSE_SCHEMA,

            options={
                "temperature": 0,
                "num_predict": MAX_TOKENS
            }
        )

        response_text = response.message.content

        if not response_text or not response_text.strip():

            raise RuntimeError(
                "Qwen3 returned an empty response."
            )

        # ----------------------------------------------------
        # PARSE JSON
        # ----------------------------------------------------

        result = json.loads(response_text)

        if not isinstance(result, dict):

            raise ValueError(
                "Qwen3 returned an invalid JSON object."
            )

        claims = result.get("claims", [])

        if not isinstance(claims, list):

            raise ValueError(
                "The claims field must be a list."
            )

        formatted_claims = []

        # ----------------------------------------------------
        # VALIDATE AND FORMAT CLAIMS
        # ----------------------------------------------------

        for claim in claims:

            if not isinstance(claim, dict):
                continue

            section = claim.get("section", "").strip()

            text = claim.get("text", "").strip()

            sources = claim.get("sources", [])

            if not text:
                continue

            if not isinstance(sources, list):

                raise ValueError(
                    "Claim sources must be provided as a list."
                )

            valid_sources = []

            for source_id in sources:

                if isinstance(source_id, bool):
                    continue

                if not isinstance(source_id, int):
                    continue

                if 1 <= source_id <= number_of_sources:

                    if source_id not in valid_sources:

                        valid_sources.append(source_id)

            if valid_sources:

                citation_text = " ".join(
                    f"[SOURCE {source_id}]"
                    for source_id in valid_sources
                )

            else:

                citation_text = "[EVIDENCE GAP]"

            if section:

                formatted_claim = (
                    f"{section}: {text} {citation_text}"
                )

            else:

                formatted_claim = (
                    f"{text} {citation_text}"
                )

            formatted_claims.append(formatted_claim)

        if not formatted_claims:

            raise ValueError(
                "Qwen3 did not generate any usable engineering claims."
            )

        # ----------------------------------------------------
        # FORMAT FINAL ANSWER
        # ----------------------------------------------------

        final_answer = "\n\n".join(formatted_claims)

        print(
            "[LLM] Qwen3 generation completed successfully."
        )

        print(
            f"[LLM] Generated claims: {len(formatted_claims)}"
        )

        print(
            f"[LLM] Model: {MODEL_NAME}"
        )

        print(
            f"[LLM] Prompt tokens: "
            f"{response.prompt_eval_count}"
        )

        print(
            f"[LLM] Generated tokens: "
            f"{response.eval_count}"
        )

        return final_answer

    except ollama.ResponseError as error:

        raise RuntimeError(
            f"Ollama returned an error: {error}"
        ) from error

    except ConnectionError as error:

        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Check that the Ollama server is running."
        ) from error

    except json.JSONDecodeError as error:

        raise RuntimeError(
            f"Could not parse Qwen3 JSON response: {error}"
        ) from error

    except Exception as error:

        raise RuntimeError(
            f"Qwen3 generation failed: {error}"
        ) from error


# ============================================================
# END OF GENERATOR
# ============================================================