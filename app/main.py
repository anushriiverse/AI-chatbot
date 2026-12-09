import asyncio
import logging
import os
from pathlib import Path
from instructor.exceptions import InstructorRetryException

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, status

from .schemas import (
    AnalyzeRequest,
    AskRequest,
    AskResponse,
    IngestRequest,
    IngestResponse,
    PdfUploadResponse,
    SearchRequest,
    SearchResponse,
    TextAnalysisResponse,
)
from .semantic_search import index_documents, index_pdf, search_documents
from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError
from .schemas import (
    AnalyzeRequest,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    TextAnalysisResponse,
)
from .semantic_search import index_documents, search_documents

from .analyzer import analyze_paragraph
from .schemas import AnalyzeRequest, TextAnalysisResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Locate the .env file in the project root
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

API_KEY = os.getenv("GROQ_KEY", "").strip()
MODEL = os.getenv("MODEL", "openai/gpt-oss-20b")

if not API_KEY:
    raise RuntimeError("GROQ_KEY is not set in the .env")

client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=API_KEY,
)

app = FastAPI(title="AI Chatbot & Text Analyzer API")


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=10000,
        description="The message to send to the AI model.",
    )


class ChatResponse(BaseModel):
    response: str


@app.get("/")
def home():
    return {"message": "AI chatbot is running"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty")

    for attempt in range(3):
        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": message}],
                max_tokens=200,
            )
            response_text = (
                response.choices[0].message.content if response.choices else None
            )
            if not response_text:
                raise HTTPException(
                    status_code=502, detail="No response from the AI model"
                )
            return ChatResponse(response=response_text)

        except (RateLimitError, APIConnectionError, APIStatusError) as e:
            if (
                isinstance(e, APIStatusError)
                and e.status_code < 500
                and e.status_code != 429
            ):
                raise HTTPException(
                    status_code=502, detail=f"Model API request failed: {e.message}"
                )

            logger.warning(f"Model unavailable. Attempt {attempt + 1}/3")
            if attempt == 2:
                raise HTTPException(
                    status_code=503,
                    detail="Model is temporarily unavailable. Try again later.",
                )
            await asyncio.sleep(2 ** attempt)

        except HTTPException:
            raise

        except Exception as e:
            logger.exception("Unexpected error occurred in /chat")
            raise HTTPException(
                status_code=500, detail=f"Unexpected error occurred: {e}"
            )


@app.post(
    "/analyze",
    response_model=TextAnalysisResponse,
    status_code=status.HTTP_200_OK,
)
async def analyze_text(request: AnalyzeRequest) -> TextAnalysisResponse:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text cannot be empty")

    try:
        return await analyze_paragraph(text)
    except (ValidationError, InstructorRetryException) as exc:
        logger.error("Schema validation failed for /analyze: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Model output failed schema validation: {exc}",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error occurred in /analyze")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Text analysis service error: {exc}",
        ) from exc

@app.post("/documents", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def ingest_documents(request: IngestRequest) -> IngestResponse:
    try:
        chunks_stored = index_documents(request.documents)
        return IngestResponse(
            documents_processed=len(request.documents),
            chunks_stored=chunks_stored,
        )
    except Exception as exc:
        logger.exception("Failed to index documents")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document indexing failed: {exc}",
        ) from exc


@app.post("/search", response_model=SearchResponse, status_code=status.HTTP_200_OK)
def semantic_search(request: SearchRequest) -> SearchResponse:
    try:
        matches = search_documents(
            query=request.query.strip(),
            top_k=request.top_k,
            category=request.category,
        )
        return SearchResponse(query=request.query, results=matches)
    except Exception as exc:
        logger.exception("Semantic search failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search failed: {exc}",
        ) from exc

@app.post(
    "/upload-pdf",
    response_model=PdfUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_pdf(file: UploadFile = File(...)) -> PdfUploadResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    try:
        file_bytes = await file.read()
        pages_extracted, chunks_stored = index_pdf(file_bytes, file.filename)
        return PdfUploadResponse(
            filename=file.filename,
            pages_extracted=pages_extracted,
            chunks_stored=chunks_stored,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to process uploaded PDF")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process PDF: {exc}",
        ) from exc


@app.post("/ask", response_model=AskResponse, status_code=status.HTTP_200_OK)
async def ask_documents(request: AskRequest) -> AskResponse:
    # 1. Retrieve semantically relevant chunks from ChromaDB
    matches = search_documents(
        query=request.question.strip(),
        top_k=request.top_k,
        category=request.filename,
    )

    if not matches:
        return AskResponse(
            question=request.question,
            answer="I could not find any relevant information in the uploaded documents.",
            sources=[],
        )

    # 2. Format retrieved chunks into grounded context
    context_blocks = "\n\n".join(
        f"\n{m.text}" for m in matches
    )

    rag_system_prompt = (
        "You are a precise document Q&A assistant. Answer the user's question using ONLY "
        "the provided context excerpts. Cite the source ID (e.g.,) "
        "when stating facts. If the answer is not contained in the context, state clearly "
        "that the document does not mention it—never guess or use outside knowledge."
    )

    # 3. Generate grounded answer via Groq
    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": rag_system_prompt},
                {
                    "role": "user",
                    "content": f"Context:\n{context_blocks}\n\nQuestion: {request.question}",
                },
            ],
            temperature=0.2,
            max_tokens=1500,
            reasoning_effort="low",
        )
        answer_text = (
            response.choices[0].message.content if response.choices else None
        )
        if not answer_text:
            raise HTTPException(status_code=502, detail="No response from the AI model.")

        return AskResponse(
            question=request.question,
            answer=answer_text.strip(),
            sources=matches,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("RAG Q&A failed in /ask")
        raise HTTPException(
            status_code=503,
            detail=f"Document Q&A service error: {exc}",
        ) from exc

@app.post("/ask", response_model=AskResponse, status_code=status.HTTP_200_OK)
async def ask_documents(request: AskRequest) -> AskResponse:
    matches = search_documents(
        query=request.question.strip(),
        top_k=request.top_k,
        category=request.filename,
    )

    if not matches:
        return AskResponse(
            question=request.question,
            answer="I could not find any relevant information in the uploaded documents.",
            citations=[],
        )

    context_sections: list[str] = []
    citations: list[Citation] = []

    for idx, match in enumerate(matches, start=1):
        page_label = f", Page {match.page_number}" if match.page_number else ""
        source_header = f"[Source {idx}: {match.category}{page_label}]"
        context_sections.append(f"{source_header}\n{match.text}")

        citations.append(
            Citation(
                source_number=idx,
                filename=match.category,
                page_number=match.page_number,
                chunk_id=match.chunk_id,
                similarity_score=match.similarity_score,
                excerpt=match.text,
            )
        )

    injected_context = "\n\n---\n\n".join(context_sections)

    rag_system_prompt = (
        "You are a precise document-based AI assistant. Answer the user's question using ONLY "
        "the numbered source excerpts provided below.\n"
        "RULES:\n"
        "1. Cite your sources inline immediately after each claim using the exact format "
        "[Source 1], [Source 2], etc.\n"
        "2. If the provided sources do not contain enough information to answer the question, "
        "state clearly: 'The uploaded document does not contain information to answer this question.'\n"
        "3. Never rely on outside knowledge or speculate beyond the text."
    )

    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": rag_system_prompt},
                {
                    "role": "user",
                    "content": f"Sources:\n{injected_context}\n\nQuestion: {request.question}",
                },
            ],
            temperature=0.1,
            max_tokens=1500,
            reasoning_effort="low",
        )
        answer_text = (
            response.choices[0].message.content if response.choices else None
        )
        if not answer_text:
            raise HTTPException(status_code=502, detail="No response from the AI model.")

        return AskResponse(
            question=request.question,
            answer=answer_text.strip(),
            citations=citations,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("RAG Q&A failed in /ask")
        raise HTTPException(
            status_code=503,
            detail=f"Document Q&A service error: {exc}",
        ) from exc