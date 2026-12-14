# AI Document Q&A & Semantic Search API (RAG)

A production-ready Retrieval-Augmented Generation (RAG) and NLP analysis microservice built with **FastAPI**, **Pydantic v2**, **ChromaDB**, **Sentence Transformers**, and **Groq**, complete with an automated **DeepEval** benchmarking pipeline.

---

## Key Features

* **Citation-Backed Document Q&A (`POST /ask`):** Retrieves the most relevant PDF chunks via semantic similarity, injects numbered source blocks into the prompt, enforces strict context-only refusal rules, and returns inline `[Source N]` citations paired with filenames, page numbers, similarity scores, and raw excerpts.
* **PDF & Text Ingestion (`POST /upload-pdf`, `POST /upload-pdfs`, `POST /documents`):** Extracts selectable text page-by-page using `pypdf`, splits content with overlapping chunking, embeds chunks locally using `all-MiniLM-L6-v2`, and persists vectors in **ChromaDB**.
* **Semantic Vector Search (`POST /search`):** Queries indexed documents by meaning rather than exact keyword overlap, with optional filename/category metadata filtering.
* **Structured NLP Text Analyzer (`POST /analyze`):** Extracts named entities, sentiment labels with confidence scores, content categories, key takeaways, and validated summaries using strict Pydantic v2 schemas.
* **Automated RAG Evaluation (`eval_rag.py`):** Benchmarks **Faithfulness**, **Answer Relevancy**, and **Contextual Precision** using **DeepEval** and a rate-limited custom `GroqJudge`, exporting timestamped JSON reports to `eval_results/`.

---

## Project Structure

```text
ai-chatbot-AIPE/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI routes (/chat, /analyze, /documents, /search, /upload-pdf, /ask)
│   ├── schemas.py           # Strict Pydantic v2 request/response and citation models
│   ├── analyzer.py          # Structured NLP extraction logic
│   └── semantic_search.py   # PDF parsing, overlapping chunking, SentenceTransformers & ChromaDB
├── eval_rag.py              # DeepEval automated RAG benchmark script with GroqJudge
├── eval_results/            # Timestamped JSON evaluation reports (auto-generated)
├── chroma_db/               # Local persistent ChromaDB vector store (git-ignored)
├── .env                     # Environment secrets (GROQ_KEY, MODEL)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Tech Stack

* **API Framework:** FastAPI, Uvicorn, Python-Multipart
* **Validation:** Pydantic v2 (`extra="forbid"`, custom field validators)
* **LLM Inference:** Groq API (`openai/gpt-oss-20b` via OpenAI-compatible async client)
* **Vector Database & Embeddings:** ChromaDB (`PersistentClient`), `sentence-transformers` (`all-MiniLM-L6-v2`), `pypdf`
* **Evaluation & Testing:** DeepEval, Pytest / FastAPI `TestClient`

---

## Setup & Installation

### 1. Clone the Repository & Create a Virtual Environment

```bash
git clone <your-repository-url>
cd ai-chatbot-AIPE

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install fastapi uvicorn python-multipart pydantic python-dotenv openai chromadb sentence-transformers pypdf deepeval "portalocker[win32]"
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_KEY=your_groq_api_key_here
MODEL=openai/gpt-oss-20b
# Optional: override the judge model used in eval_rag.py
# JUDGE_MODEL=openai/gpt-oss-20b
```

---

## Running the API

Start the FastAPI development server:

```bash
uvicorn app.main:app --reload
```

Open the interactive Swagger UI documentation in your browser at:
`http://127.0.0.1:8000/docs`

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/chat` | General conversational AI endpoint powered by Groq. |
| `POST` | `/analyze` | Extracts entities, sentiment, category tags, key points, and a validated summary from raw text. |
| `POST` | `/documents` | Indexes a batch of raw text documents with custom IDs and categories into ChromaDB. |
| `POST` | `/search` | Performs semantic vector search across indexed chunks with optional category/filename filtering. |
| `POST` | `/upload-pdf` | Extracts text from a single `.pdf` file, tracks physical page numbers, chunks, and indexes into ChromaDB. |
| `POST` | `/upload-pdfs` | Batch-uploads and indexes multiple `.pdf` files in a single request. |
| `POST` | `/ask` | Answers natural-language questions strictly from uploaded documents with inline `[Source N]` citations. |

### Example `/ask` Request & Response

**Request (`POST /ask`):**
```json
{
  "question": "How many learned layers, parameters, and neurons does the network contain?",
  "top_k": 3,
  "filename": "AlexNet-DL_paper.pdf"
}
```

**Response (`200 OK`):**
```json
{
  "question": "How many learned layers, parameters, and neurons does the network contain?",
  "answer": "The network contains eight learned layers—five convolutional layers and three fully-connected layers ending in a 1000-way softmax [Source 1], with 60 million parameters and 650,000 neurons [Source 1].",
  "citations": [
    {
      "source_number": 1,
      "filename": "alexnet-dl_paper.pdf",
      "page_number": 1,
      "chunk_id": "AlexNet-DL_paper.pdf_page_1_chunk_0",
      "similarity_score": 0.6842,
      "excerpt": "The neural network, which has 60 million parameters and 650,000 neurons, consists of five convolutional layers..."
    }
  ]
}
```

---

## Running RAG Evaluations

1. Ensure at least one PDF (e.g., `AlexNet-DL_paper.pdf`) has been indexed via `POST /upload-pdf`.
2. Stop the running Uvicorn server (`Ctrl + C`) so `TestClient` has exclusive access to `chroma_db/`.
3. Run the evaluation script:

```bash
python eval_rag.py
```

`eval_rag.py` spaces requests (`min_interval_sec=7.0`) and runs sequentially (`run_async=False`) to stay within Groq's free-tier rate limits, scoring each test case on **Faithfulness**, **Answer Relevancy**, and **Contextual Precision**, and saving a detailed report to `eval_results/rag_eval_<timestamp>.json`.

---

## Git Hygiene

Local runtime artifacts are excluded via `.gitignore`:

```gitignore
.env
venv/
__pycache__/
chroma_db/
.deepeval/
```

To rebuild `chroma_db/` on a fresh clone, start the server and re-upload your PDFs via `POST /upload-pdf` or `POST /upload-pdfs`.