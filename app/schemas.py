from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    type: Literal["Person", "Organization", "Location", "Product", "Date", "Other"] = Field(
        ...,
        description="Entity classification.",
    )


class SentimentAnalysis(BaseModel):
    label: Literal["Positive", "Negative", "Neutral", "Mixed"] = Field(
        ...,
        description="Overall emotional tone of the paragraph.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )


class ContentCategory(BaseModel):
    primary_category: Literal[
        "Technology", "Finance", "Healthcare", "News", "Opinion", "Other"
    ] = Field(..., description="Dominant subject domain.")
    sub_tags: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 concise topic tags.",
    )


class TextAnalysisResponse(BaseModel):
    entities: list[ExtractedEntity] = Field(
        default_factory=list,
        description="Named entities explicitly stated in the text. Empty list if none exist.",
    )
    sentiment: SentimentAnalysis
    categorization: ContentCategory
    key_points: list[str] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="3 to 5 concise factual takeaways from the paragraph.",
    )
    summary: str = Field(
        ...,
        max_length=300,
        description="A 1-2 sentence synthesis of the paragraph (max 300 characters).",
    )

    @field_validator("summary")
    @classmethod
    def summary_must_end_with_punctuation(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned[-1] not in {".", "!", "?"}:
            raise ValueError("Summary must be a complete sentence ending with '.', '!', or '?'.")
        return cleaned

class DocumentItem(BaseModel):
    id: str = Field(..., min_length=1, description="Unique document identifier.")
    text: str = Field(..., min_length=10, description="Document content to index.")
    category: str = Field(default="general", description="Optional category tag for filtering.")


class IngestRequest(BaseModel):
    documents: list[DocumentItem] = Field(..., min_length=1, max_length=100)


class IngestResponse(BaseModel):
    documents_processed: int
    chunks_stored: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000, description="Natural language search query.")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of top matching chunks to return.")
    category: str | None = Field(default=None, description="Optional category filter.")


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    category: str
    text: str
    similarity_score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]

class PdfUploadResponse(BaseModel):
    filename: str
    pages_extracted: int
    chunks_stored: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, description="Question about your uploaded documents.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of relevant chunks to retrieve.")
    filename: str | None = Field(default=None, description="Optional PDF filename to restrict search to a single file.")


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SearchResult]