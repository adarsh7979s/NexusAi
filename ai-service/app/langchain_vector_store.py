"""
LangChain Vector Store adapter module.

Integrates LangChain's Chroma vector store directly on top of the existing
Nexus AI ChromaDB database without creating duplicate storage or incompatible
vector spaces.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from app import config
from app import vector_store
from app.langchain_embeddings import get_langchain_embeddings
from app.vector_store import SearchResult

logger = logging.getLogger(__name__)


def get_langchain_vector_store() -> Chroma:
    """
    Return a LangChain Chroma vector store wrapping the shared, existing ChromaDB collection.
    """
    # Ensure underlying collection and persistent client are initialized
    vector_store._get_collection()

    embeddings = get_langchain_embeddings()
    return Chroma(
        client=vector_store._client,
        collection_name=config.CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
    )


def get_langchain_retriever(
    top_k: int = 5,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    user_id: str | None = None,
) -> VectorStoreRetriever:
    """
    Construct a LangChain retriever with optional metadata filters.
    """
    lc_store = get_langchain_vector_store()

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

    search_kwargs: dict[str, Any] = {"k": top_k}
    if where_filter:
        search_kwargs["filter"] = where_filter

    return lc_store.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs,
    )


async def langchain_similarity_search(
    query: str,
    top_k: int = 5,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    user_id: str | None = None,
) -> list[SearchResult]:
    """
    Perform dense vector search through the LangChain Chroma wrapper and return
    Nexus AI SearchResult objects with parsed provenance metadata.
    """
    lc_store = get_langchain_vector_store()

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

    # Fetch extra if page filtering is required
    fetch_k = top_k * 4 if page_number is not None else top_k

    # Use similarity search with scores (distance)
    docs_and_scores = await lc_store.asimilarity_search_with_score(
        query=query,
        k=fetch_k,
        filter=where_filter,
    )

    results: list[SearchResult] = []
    for doc, dist in docs_and_scores:
        meta = doc.metadata or {}
        page_str = str(meta.get("page_numbers", meta.get("page", "")))
        page_nums = [int(p.strip()) for p in page_str.split(",") if p.strip().isdigit()]

        if page_number is not None and page_number not in page_nums:
            continue

        cid = doc.id or meta.get("chunk_id", f"{meta.get('document_id', 'doc')}::chunk")
        results.append(SearchResult(
            chunk_id=cid,
            content=doc.page_content,
            document_name=meta.get("document_name", "unknown"),
            page_numbers=page_nums,
            distance=round(float(dist), 4),
            metadata={
                **meta,
                "framework": "langchain",
            },
        ))
        if len(results) >= top_k:
            break

    return results
