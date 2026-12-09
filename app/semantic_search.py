import io
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

from .schemas import DocumentItem, SearchResult

DB_PATH = str(Path(__file__).resolve().parent.parent / "chroma_db")

chroma_client = chromadb.PersistentClient(path=DB_PATH)
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = chroma_client.get_or_create_collection(
    name="semantic_documents",
    embedding_function=sentence_transformer_ef,
    metadata={"hnsw:space": "cosine"},
)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Splits text into overlapping chunks while preserving word boundaries."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        if end < len(cleaned):
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)

    return chunks


def index_documents(documents: list[DocumentItem]) -> int:
    """Chunks documents, embeds them, and upserts text + metadata into ChromaDB."""
    chunk_ids: list[str] = []
    chunk_texts: list[str] = []
    metadatas: list[dict[str, str | int]] = []

    for doc in documents:
        chunks = chunk_text(doc.text)
        for idx, chunk in enumerate(chunks):
            chunk_ids.append(f"{doc.id}_chunk_{idx}")
            chunk_texts.append(chunk)

            meta: dict[str, str | int] = {
                "document_id": doc.id,
                "category": doc.category.lower(),
                "chunk_index": idx,
            }
            if doc.page_number is not None:
                meta["page_number"] = doc.page_number
            metadatas.append(meta)

    collection.upsert(
        ids=chunk_ids,
        documents=chunk_texts,
        metadatas=metadatas,
    )
    return len(chunk_ids)


def index_pdf(file_bytes: bytes, filename: str) -> tuple[int, int]:
    """Extracts text page-by-page from a PDF and indexes each page with page numbers."""
    reader = PdfReader(io.BytesIO(file_bytes))
    page_docs: list[DocumentItem] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = (page.extract_text() or "").strip()
        if len(raw_text) < 10:
            continue

        page_docs.append(
            DocumentItem(
                id=f"{filename}_page_{page_num}",
                category=filename.lower(),
                page_number=page_num,
                text=raw_text,
            )
        )

    if not page_docs:
        raise ValueError(
            "No selectable text found in this PDF. Scanned/image-only PDFs require OCR."
        )

    chunks_stored = index_documents(page_docs)
    return len(page_docs), chunks_stored


def search_documents(
    query: str, top_k: int = 4, category: str | None = None
) -> list[SearchResult]:
    """Retrieves top-k semantically similar chunks along with page and source metadata."""
    total_items = collection.count()
    if total_items == 0:
        return []

    where_filter = {"category": category.lower()} if category else None
    n_results = min(top_k, total_items)

    raw_results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    results: list[SearchResult] = []
    for chunk_id, doc_text, meta, distance in zip(
        raw_results["ids"][0],
        raw_results["documents"][0],
        raw_results["metadatas"][0],
        raw_results["distances"][0],
    ):
        similarity = round(max(0.0, 1.0 - float(distance)), 4)
        raw_page = meta.get("page_number")
        results.append(
            SearchResult(
                chunk_id=chunk_id,
                document_id=str(meta["document_id"]),
                category=str(meta["category"]),
                page_number=int(raw_page) if raw_page is not None else None,
                text=doc_text,
                similarity_score=similarity,
            )
        )

    return results