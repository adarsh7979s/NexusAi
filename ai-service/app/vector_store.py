"""
Vector store module — ChromaDB integration.

Stores document chunk embeddings and supports similarity search.
ChromaDB is used as a local, file-based vector database that persists
between application restarts.

Design decisions
----------------
* **Persistent storage** — ChromaDB is configured with a local directory
  so vectors survive server restarts.  No external database needed.
* **Metadata-rich** — each chunk is stored with document name, page
  numbers, and chunk index so citations can be generated at query time.
* **Document-level operations** — we can list, query, and delete by
  document ID so users can manage their uploaded documents.
* **Embedding function = None** — we pass pre-computed embeddings from
  our own Ollama embedding module rather than letting Chroma call an
  external service.  This keeps all AI calls local.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import chromadb

from app import config
from app.chunking import TextChunk
from app.bm25_retriever import get_bm25_index

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    """A single similarity search result."""
    chunk_id: str
    content: str
    document_name: str
    page_numbers: list[int]
    distance: float               # lower = more similar
    metadata: dict = field(default_factory=dict)


@dataclass
class DocumentInfo:
    """Summary information about a stored document."""
    document_id: str
    document_name: str
    chunk_count: int
    total_pages: int


# ---------------------------------------------------------------------------
# Singleton-ish collection accessor
# ---------------------------------------------------------------------------

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None
_is_syncing: bool = False


def _get_collection() -> chromadb.Collection:
    """Return (and lazily create) the ChromaDB collection."""
    global _client, _collection, _is_syncing
    if _collection is None:
        _client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        _collection = _client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine similarity
        )
        logger.info(
            "ChromaDB collection '%s' ready (%d items)",
            config.CHROMA_COLLECTION_NAME, _collection.count(),
        )
        # Automatically synchronize in-memory BM25 index on first load if collection has items
        if not _is_syncing and get_bm25_index().total_docs == 0 and _collection.count() > 0:
            _is_syncing = True
            try:
                sync_bm25_from_vector_store()
            finally:
                _is_syncing = False
    return _collection


def reset_collection() -> None:
    """Reset the module-level collection (useful for tests)."""
    global _client, _collection
    _collection = None
    _client = None
    get_bm25_index().clear()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def store_chunks(
    chunks: list[TextChunk],
    embeddings: list[list[float]],
    document_id: str,
    user_id: str | None = None,
) -> int:
    """
    Store chunks and their embeddings in ChromaDB.

    Parameters
    ----------
    chunks : list[TextChunk]
        The text chunks to store.
    embeddings : list[list[float]]
        Corresponding embedding vectors (same order & length as chunks).
    document_id : str
        Unique document identifier (used for filtering / deletion).
    user_id : str | None
        Owning user identifier for multi-tenant isolation.

    Returns
    -------
    int
        Number of chunks stored.
    """
    collection = _get_collection()
    owner_id = user_id or "global"

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []
    valid_embeddings: list[list[float]] = []

    for chunk, embedding in zip(chunks, embeddings):
        if not embedding:  # skip chunks that failed to embed
            logger.warning("Skipping chunk %s — empty embedding", chunk.chunk_id)
            continue

        ids.append(chunk.chunk_id)
        documents.append(chunk.content)
        metadatas.append({
            "document_id": document_id,
            "document_name": chunk.document_name,
            "page_numbers": ",".join(str(p) for p in chunk.page_numbers),
            "chunk_index": chunk.chunk_index,
            "user_id": owner_id,
        })
        valid_embeddings.append(embedding)

    if not ids:
        logger.warning("No valid chunks to store for document %s", document_id)
        return 0

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=valid_embeddings,
    )

    # Sync valid chunks into in-memory BM25 index
    valid_chunks = [c for c, emb in zip(chunks, embeddings) if emb]
    get_bm25_index().add_chunks(valid_chunks, document_id=document_id, user_id=owner_id)

    logger.info("Stored %d chunks for document '%s' (user=%s)", len(ids), document_id, owner_id)
    return len(ids)


def search_similar(
    query_embedding: list[float],
    top_k: int = 5,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    user_id: str | None = None,
) -> list[SearchResult]:
    """
    Find the most similar chunks to a query embedding.

    Parameters
    ----------
    query_embedding : list[float]
        The query vector.
    top_k : int
        Maximum number of results to return.
    document_id : str | None
        If provided, restrict search to this document only.
    document_name : str | None
        If provided, restrict search to this document name.
    page_number : int | None
        If provided, restrict search to chunks on this page.
    user_id : str | None
        If provided, restrict search to documents owned by this user.

    Returns
    -------
    list[SearchResult]
        Results sorted by similarity (most similar first).
    """
    collection = _get_collection()

    if collection.count() == 0:
        return []

    filter_conditions: list[dict] = []
    if user_id is not None:
        filter_conditions.append({"user_id": user_id})
    if document_id:
        filter_conditions.append({"document_id": document_id})
    if document_name:
        filter_conditions.append({"document_name": document_name})

    if len(filter_conditions) == 1:
        where_filter = filter_conditions[0]
    elif len(filter_conditions) > 1:
        where_filter = {"$and": filter_conditions}
    else:
        where_filter = None

    # If filtering by page_number, fetch extra candidate chunks to filter post-retrieval
    fetch_k = min(top_k * 4 if page_number is not None else top_k, collection.count())

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        logger.error("ChromaDB search failed: %s", exc)
        return []

    search_results: list[SearchResult] = []
    if results and results["ids"] and results["ids"][0]:
        for i, chunk_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            page_str = meta.get("page_numbers", "")
            page_nums = [int(p) for p in page_str.split(",") if p.strip()]

            # Apply page_number filter if specified
            if page_number is not None and page_number not in page_nums:
                continue

            search_results.append(SearchResult(
                chunk_id=chunk_id,
                content=results["documents"][0][i] if results["documents"] else "",
                document_name=meta.get("document_name", "unknown"),
                page_numbers=page_nums,
                distance=results["distances"][0][i] if results["distances"] else 0.0,
                metadata=meta,
            ))
            if len(search_results) >= top_k:
                break

    return search_results


def delete_document(document_id: str, user_id: str | None = None) -> int:
    """
    Delete all chunks belonging to a document.
    When user_id is provided, enforces strict ownership check.

    Returns the number of chunks deleted.
    """
    collection = _get_collection()

    where_clause: dict = (
        {"$and": [{"document_id": document_id}, {"user_id": user_id}]}
        if user_id is not None
        else {"document_id": document_id}
    )

    # Find all chunk IDs for this document (and user if scoped)
    try:
        existing = collection.get(
            where=where_clause,
            include=[],
        )
    except Exception:
        return 0

    if not existing["ids"]:
        return 0

    count = len(existing["ids"])
    collection.delete(ids=existing["ids"])
    get_bm25_index().delete_document(document_id)
    logger.info("Deleted %d chunks for document '%s'", count, document_id)
    return count


def sync_bm25_from_vector_store() -> int:
    """
    Read all chunks currently in ChromaDB and populate the BM25 index.
    Useful on server startup or when restarting the application.
    """
    # Clear BM25 index first to prevent duplicate or stale chunks from deleted documents
    get_bm25_index().clear()

    collection = _get_collection()
    if collection.count() == 0:
        return 0

    all_data = collection.get(include=["documents", "metadatas"])
    count = 0
    for chunk_id, content, meta in zip(all_data["ids"], all_data["documents"], all_data["metadatas"]):
        page_str = meta.get("page_numbers", "")
        page_nums = [int(p) for p in page_str.split(",") if p.strip()]
        chunk = TextChunk(
            chunk_id=chunk_id,
            content=content,
            document_name=meta.get("document_name", "unknown"),
            page_numbers=page_nums,
            chunk_index=int(meta.get("chunk_index", 0)),
            metadata=meta,
        )
        get_bm25_index().add_chunk(
            chunk,
            document_id=meta.get("document_id", "unknown"),
            user_id=meta.get("user_id", "global"),
        )
        count += 1

    logger.info("Synchronized %d chunks from ChromaDB into BM25 index", count)
    return count


def list_documents(user_id: str | None = None) -> list[DocumentInfo]:
    """
    List all documents currently stored in the vector database.
    When user_id is provided, returns only documents owned by that user.

    Returns
    -------
    list[DocumentInfo]
        One entry per unique document.
    """
    collection = _get_collection()

    if collection.count() == 0:
        return []

    get_kwargs: dict = {"include": ["metadatas"]}
    if user_id is not None:
        get_kwargs["where"] = {"user_id": user_id}

    all_data = collection.get(**get_kwargs)

    # Group by document_id
    doc_map: dict[str, dict] = {}
    for meta in all_data["metadatas"]:
        doc_id = meta.get("document_id", "unknown")
        if doc_id not in doc_map:
            doc_map[doc_id] = {
                "document_name": meta.get("document_name", "unknown"),
                "chunk_count": 0,
                "pages": set(),
            }
        doc_map[doc_id]["chunk_count"] += 1
        page_str = meta.get("page_numbers", "")
        for p in page_str.split(","):
            if p.strip():
                doc_map[doc_id]["pages"].add(int(p.strip()))

    return [
        DocumentInfo(
            document_id=doc_id,
            document_name=info["document_name"],
            chunk_count=info["chunk_count"],
            total_pages=max(info["pages"]) if info["pages"] else 0,
        )
        for doc_id, info in doc_map.items()
    ]


def document_exists(document_id: str, user_id: str | None = None) -> bool:
    """Check if a document with this ID already exists (scoped by user_id if given)."""
    collection = _get_collection()
    where_clause: dict = (
        {"$and": [{"document_id": document_id}, {"user_id": user_id}]}
        if user_id is not None
        else {"document_id": document_id}
    )
    try:
        result = collection.get(
            where=where_clause,
            include=[],
            limit=1,
        )
        return bool(result["ids"])
    except Exception:
        return False
