from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

from .schemas import DocumentItem, SearchResult

# Store the vector database in a `chroma_db` folder at your project root
DB_PATH = str(Path(__file__).resolve().parent.parent / "chroma_db")

chroma_client = chromadb.PersistentClient(path=DB_PATH)

# Downloads `all-MiniLM-L6-v2` (~80MB) locally on first run and generates 384-dim embeddings
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Configure HNSW index to use cosine distance so similarity = 1 - distance
collection = chroma_client.get_or_create_collection(
    name="semantic_documents",
    embedding_function=sentence_transformer_ef,
    metadata={"hnsw:space": "cosine"},
)


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Splits long documents into overlapping chunks while preserving word boundaries."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        if end < len(cleaned):
            # Snap back to the nearest space so words are not sliced in half
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)

    return chunks


def index_documents(documents: list[DocumentItem]) -> int:
    """Chunks documents, converts them to embeddings, and upserts into ChromaDB."""
    chunk_ids: list[str] = []
    chunk_texts: list[str] = []
    metadatas: list[dict[str, str | int]] = []

    for doc in documents:
        chunks = chunk_text(doc.text)
        for idx, chunk in enumerate(chunks):
            chunk_ids.append(f"{doc.id}_chunk_{idx}")
            chunk_texts.append(chunk)
            metadatas.append(
                {
                    "document_id": doc.id,
                    "category": doc.category.lower(),
                    "chunk_index": idx,
                }
            )

    # `upsert` embeds `documents` automatically via sentence_transformer_ef and saves them
    collection.upsert(
        ids=chunk_ids,
        documents=chunk_texts,
        metadatas=metadatas,
    )
    return len(chunk_ids)


def search_documents(
    query: str, top_k: int = 3, category: str | None = None
) -> list[SearchResult]:
    """Embeds the user query and retrieves the top-k semantically similar chunks."""
    if collection.count() == 0:
        return []

    where_filter = {"category": category.lower()} if category else None
    n_results = min(top_k, collection.count())

    raw_results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    results: list[SearchResult] = []
    ids = raw_results["ids"][0]
    docs = raw_results["documents"][0]
    metas = raw_results["metadatas"][0]
    distances = raw_results["distances"][0]

    for chunk_id, doc_text, meta, distance in zip(ids, docs, metas, distances):
        # Chroma returns cosine distance (0 = identical, 2 = opposite)
        cosine_similarity = round(max(0.0, 1.0 - float(distance)), 4)
        results.append(
            SearchResult(
                chunk_id=chunk_id,
                document_id=str(meta["document_id"]),
                category=str(meta["category"]),
                text=doc_text,
                similarity_score=cosine_similarity,
            )
        )

    return results