from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


# ==========================================
# 1. Text Analyzer Schemas (/analyze)
# ==========================================

class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        min_length=20,
        max_length=5000,
        description="Unstructured paragraph to analyze (20 to 5,000 characters).",
    )


class ExtractedEntity(BaseModel):
    name: str = Field(..., min_length=1, description="Exact entity name as mentioned in the text.")
    type: Literal["Person", "Organization", "Location", "Product", "Date", "Other"]


class SentimentAnalysis(BaseModel):
    label: Literal["Positive", "Negative", "Neutral", "Mixed"]
    confidence: float = Field(..., ge=0.0, le=1.0)


class ContentCategory(BaseModel):
    primary_category: Literal[
        "Technology", "Finance", "Healthcare", "News", "Opinion", "Other"
    ]
    sub_tags: list[str] = Field(default_factory=list, max_length=3)


class TextAnalysisResponse(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    sentiment: SentimentAnalysis
    categorization: ContentCategory
    key_points: list[str] = Field(..., min_length=3, max_length=5)
    summary: str = Field(..., max_length=300)

    @field_validator("summary")
    @classmethod
    def summary_must_end_with_punctuation(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned[-1] not in {".", "!", "?"}:
            raise ValueError("Summary must be a complete sentence ending with '.', '!', or '?'.")
        return cleaned


# ==========================================
# 2. Semantic Search Schemas (/documents, /search)
# ==========================================

class DocumentItem(BaseModel):
    id: str = Field(..., min_length=1, description="Unique document identifier.")
    text: str = Field(..., min_length=10, description="Document content to index.")
    category: str = Field(default="general", description="Category or filename tag.")
    page_number: int | None = Field(
        default=None, description="Source page number if extracted from a PDF."
    )


class IngestRequest(BaseModel):
    documents: list[DocumentItem] = Field(..., min_length=1, max_length=100)


class IngestResponse(BaseModel):
    documents_processed: int
    chunks_stored: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=20)
    category: str | None = Field(default=None)


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    category: str
    page_number: int | None = None
    text: str
    similarity_score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


# ==========================================
# 3. PDF RAG & Citation Schemas (/upload-pdf, /ask)
# ==========================================

class PdfUploadResponse(BaseModel):
    filename: str
    pages_extracted: int
    chunks_stored: int


class Citation(BaseModel):
    source_number: int
    filename: str
    page_number: int | None = None
    chunk_id: str
    similarity_score: float
    excerpt: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)
    filename: str | None = Field(
        default=None,
        description="Optional PDF filename to restrict search to a single document.",
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]