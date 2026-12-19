# Engineering RAG Assistant

A locally operated Retrieval-Augmented Generation (RAG) system designed to answer engineering questions using technical research documents.

The system combines semantic retrieval, keyword-based retrieval, hybrid ranking, cross-encoder reranking, local LLM generation and evidence verification.

## 1. Features

- PDF document ingestion and text extraction
- Text cleaning and preprocessing
- Document chunking
- Dense vector embeddings using BAAI/bge-small-en-v1.5
- Vector storage and similarity search using Qdrant
- Keyword retrieval using BM25
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Local answer generation using Qwen3 8B through Ollama
- Citation verification
- Semantic evidence verification
- Retrieval evaluation using Precision@K, Recall@K, MRR and nDCG

## 2. System Architecture

### Document Processing Pipeline

PDF Documents → PDF Extraction → Text Preprocessing → Document Chunking → Embedding Generation → Qdrant Vector Database

### Question Answering Pipeline

User Query → Semantic Retrieval + BM25 → Reciprocal Rank Fusion → Cross-Encoder Reranking → Qwen3 8B Generation → Citation Verification → Semantic Evidence Verification → Final Answer

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| PDF extraction | PyMuPDF |
| Text splitting | LangChain Text Splitters |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector database | Qdrant |
| Keyword retrieval | BM25 |
| Hybrid retrieval | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Language model | Qwen3 8B |
| Local model runtime | Ollama |
| Semantic verification | DeBERTa NLI |

## 4. Project Structure

```text
engineering_rag_assistant/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── chunks/
│
├── embeddings/
│
├── evaluation/
│   ├── evaluate_retrieval.py
│   ├── retrieval_test_questions.json
│   ├── test_evidence_relevance.py
│   ├── test_semantic_verifier.py
│   └── test_verification_cases.py
│
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── chunking/
│   ├── embeddings/
│   ├── retrieval/
│   ├── reranking/
│   ├── generation/
│   └── verification/
│
├── vector_database/
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Requirements

- Python 3.10 or later
- Git
- Ollama
- Sufficient RAM and disk space for local AI models
- Engineering research PDF documents

## 6. Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd engineering_rag_assistant
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 7. Local Language Model

Install Ollama:

https://ollama.com/

Download Qwen3 8B:

```bash
ollama pull qwen3:8b
```

Ensure the Ollama service is running before executing the RAG pipeline.

## 8. Document Ingestion

Place your research PDFs inside:

```text
data/raw/
```

The project contains separate modules for:

1. PDF extraction
2. Text preprocessing
3. Document chunking
4. Embedding generation
5. Qdrant vector database construction

Run these commands from the project root, after verifying the module configurations:

```bash
python -m src.ingestion.extract_pdfs
python -m src.preprocessing.clean_text
python -m src.chunking.chunk_documents
python -m src.embeddings.generate_embeddings
python -m src.retrieval.vector_database
```

Generated data, embeddings and the local vector database are not included in this repository.

## 9. Run the RAG Assistant

From the project root:

```bash
python -m src.generation.rag_pipeline
```

The pipeline uses the locally configured Qdrant collection, embedding model, reranker and Ollama language model.

## 10. Evaluation

Run retrieval evaluation:

```bash
python -m evaluation.evaluate_retrieval
```

Run evidence relevance tests:

```bash
python -m evaluation.test_evidence_relevance
```

Run semantic verification tests:

```bash
python -m evaluation.test_semantic_verifier
```

Run verification cases:

```bash
python -m evaluation.test_verification_cases
```

### Evaluation Metrics

- Precision@5
- Recall@5
- Recall@10
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG)
- Source coverage

Evaluation results depend on the document collection and relevance labels used.

## 11. Current Limitations

- Retrieval quality depends on the quality and coverage of indexed research documents.
- The current benchmark is small and should not be interpreted as proof of general engineering accuracy.
- Semantic verification models can misinterpret technical paraphrases and abbreviations.
- Dynamic web search is not currently implemented.
- The system is a research assistant, not a certified engineering decision or safety-control system.
- Generated answers require engineering review before being used in safety-critical applications.

## 12. Future Development — Version 2

Planned improvements:

- Dynamic web search and external research retrieval
- Academic research API integration
- Automatic retrieval of relevant technical documents
- Intelligent query routing
- Improved document quality assessment
- Expanded engineering evaluation datasets
- Web-based user interface
- API deployment

## 13. Version

**Version:** 1.0.0

**Status:** Initial research prototype.