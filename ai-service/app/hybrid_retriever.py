"""
Hybrid Retriever module.

Combines Dense Semantic Retrieval (ChromaDB + nomic-embed-text) with
Sparse Lexical Retrieval (BM25Okapi) using Reciprocal Rank Fusion (RRF).

Why Hybrid Search?
------------------
* Dense semantic search understands synonyms, concepts, and phrasing variance
  (e.g., "annual earnings" matches "total revenue").
* Sparse keyword search excels at precise term matches, technical codes, product
  names, and exact identifiers (e.g., "ISO-27001", "Project Orion", "$450 million").
* Combining both mitigates the weaknesses of each, producing higher recall and
  better mean reciprocal rank.

Reciprocal Rank Fusion (RRF) algorithm:
---------------------------------------
Given rankings from M retrieval systems (e.g. dense and sparse), for document d:
    RRF_score(d) = sum_{m in M} [ w_m / (k + rank_m(d)) ]

Where:
    k = smoothing constant (default: 60)
    rank_m(d) = 1-based rank of document d in system m
    w_m = weight of system m (default: 1.0 each)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from app.bm25_retriever import get_bm25_index, IndexedDocument
from app.embeddings import generate_embedding
from app.vector_store import SearchResult, search_similar

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "sparse", "hybrid"]


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]],
    weights: list[float] | None = None,
    k: int = 60,
    top_k: int = 5,
) -> list[SearchResult]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    ranked_lists : list[list[SearchResult]]
        Ranked lists from different retrieval algorithms.
    weights : list[float] | None
        Optional multiplier for each retrieval list (defaults to 1.0 each).
    k : int
        RRF smoothing constant (standard default is 60).
    top_k : int
        Number of fused results to return.

    Returns
    -------
    list[SearchResult]
        Consolidated and re-ranked list of SearchResult items.
    """
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)

    # Accumulate RRF scores per chunk_id
    # chunk_id -> (rrf_score, SearchResult)
    doc_scores: dict[str, float] = {}
    doc_objects: dict[str, SearchResult] = {}

    for list_idx, result_list in enumerate(ranked_lists):
        w = weights[list_idx]
        for rank_zero, result in enumerate(result_list):
            rank = rank_zero + 1  # 1-based rank
            rrf_contrib = w / (k + rank)
            cid = result.chunk_id
            doc_scores[cid] = doc_scores.get(cid, 0.0) + rrf_contrib
            if cid not in doc_objects:
                doc_objects[cid] = result

    if not doc_scores:
        return []

    # Sort descending by RRF score
    sorted_items = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

    # Normalize scores: highest gets distance = 1 - (score / max_score)
    max_score = sorted_items[0][1] if sorted_items else 1.0

    fused_results: list[SearchResult] = []
    for cid, score in sorted_items[:top_k]:
        base_item = doc_objects[cid]
        # Inverted distance so lower distance corresponds to higher RRF score
        normalized_distance = round(max(0.0, 1.0 - (score / max_score)), 4)
        fused_item = SearchResult(
            chunk_id=base_item.chunk_id,
            content=base_item.content,
            document_name=base_item.document_name,
            page_numbers=base_item.page_numbers,
            distance=normalized_distance,
            metadata={
                **base_item.metadata,
                "rrf_score": round(score, 6),
            },
        )
        fused_results.append(fused_item)

    return fused_results


def _indexed_doc_to_search_result(doc: IndexedDocument, score: float, max_score: float) -> SearchResult:
    """Convert a BM25 IndexedDocument to a SearchResult."""
    # Convert BM25 score to an approximate cosine-like distance: higher score -> lower distance
    norm_dist = round(max(0.0, 1.0 - (score / max_score if max_score > 0 else 1.0)), 4)
    return SearchResult(
        chunk_id=doc.chunk_id,
        content=doc.content,
        document_name=doc.document_name,
        page_numbers=doc.page_numbers,
        distance=norm_dist,
        metadata={
            **doc.metadata,
            "document_id": doc.document_id,
            "document_name": doc.document_name,
            "bm25_score": round(score, 4),
        },
    )


def retrieve_sparse(
    query: str,
    top_k: int = 5,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    user_id: str | None = None,
) -> list[SearchResult]:
    """
    Perform pure sparse lexical retrieval using BM25Okapi.
    """
    bm25 = get_bm25_index()
    sparse_raw = bm25.search(
        query=query,
        top_k=top_k,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        user_id=user_id,
    )
    max_bm25_score = sparse_raw[0][1] if sparse_raw else 1.0
    return [
        _indexed_doc_to_search_result(doc, score, max_bm25_score)
        for doc, score in sparse_raw
    ]


async def retrieve_hybrid(
    query: str,
    top_k: int = 5,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    user_id: str | None = None,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    rrf_k: int = 60,
    fetch_multiplier: int = 2,
) -> list[SearchResult]:
    """
    Perform hybrid retrieval combining dense vector search and sparse BM25 search.

    Parameters
    ----------
    query : str
        Search query.
    top_k : int
        Number of final results to return.
    document_id : str | None
        Optional document ID filter.
    document_name : str | None
        Optional document name filter.
    page_number : int | None
        Optional page number filter.
    dense_weight : float
        Weight for dense semantic ranking in RRF.
    sparse_weight : float
        Weight for sparse lexical ranking in RRF.
    rrf_k : int
        RRF smoothing constant (default: 60).
    fetch_multiplier : int
        Multiplier for candidate pool size before fusion (default: 2 * top_k).

    Returns
    -------
    list[SearchResult]
        Fused results ranked by RRF score.
    """
    candidate_k = max(top_k * fetch_multiplier, 10)

    # 1. Dense retrieval (ChromaDB)
    try:
        query_embedding = await generate_embedding(query)
        dense_results = search_similar(
            query_embedding=query_embedding,
            top_k=candidate_k,
            document_id=document_id,
            document_name=document_name,
            page_number=page_number,
            user_id=user_id,
        )
    except Exception as exc:
        logger.warning("Dense retrieval failed: %s; falling back to sparse only", exc)
        dense_results = []

    # 2. Sparse retrieval (BM25)
    bm25 = get_bm25_index()
    sparse_raw = bm25.search(
        query=query,
        top_k=candidate_k,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        user_id=user_id,
    )

    max_bm25_score = sparse_raw[0][1] if sparse_raw else 1.0
    sparse_results = [
        _indexed_doc_to_search_result(doc, score, max_bm25_score)
        for doc, score in sparse_raw
    ]

    # If one of the systems returned no results, fallback to the other
    if not dense_results and not sparse_results:
        return []
    if not dense_results:
        return sparse_results[:top_k]
    if not sparse_results:
        return dense_results[:top_k]

    # 3. Fuse rankings with RRF
    return reciprocal_rank_fusion(
        ranked_lists=[dense_results, sparse_results],
        weights=[dense_weight, sparse_weight],
        k=rrf_k,
        top_k=top_k,
    )
