"""
RAG (Retrieval Augmented Generation) pipeline module.

Orchestrates the Advanced RAG flow:
1. Optional Query Rewriting (resolves conversational anaphora and pronouns).
2. Retrieval stage: Dense, Sparse (BM25), or Hybrid (Dense + BM25 with RRF).
3. Optional Reranking stage (deep relevance scoring using local LLM or cross-scorer).
4. Prompt building with provenance citations.
5. Answer generation using local Llama 3.2 3B.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Sequence

from app.config import RAG_SYSTEM_PROMPT, RAG_TOP_K
from app.embeddings import generate_embedding
from app.hybrid_retriever import retrieve_hybrid, retrieve_sparse
from app.llm import generate_response, generate_response_stream
from app.query_rewriter import rewrite_query
from app.reranker import rerank_results, RerankMethod
from app.schemas import Message
from app.security_utils import sanitize_retrieved_chunk, wrap_untrusted_context
from app.vector_store import SearchResult, search_similar

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "sparse", "hybrid"]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SourceReference:
    """A single source cited in a RAG answer."""
    document_name: str
    page_numbers: list[int]
    chunk_preview: str            # first N chars of the chunk
    relevance_score: float        # 1 - distance (higher = more relevant)


@dataclass
class RAGResponse:
    """Complete RAG query result."""
    answer: str
    model: str
    sources: list[SourceReference] = field(default_factory=list)
    context_chunks_used: int = 0
    query: str = ""
    rewritten_query: str | None = None
    was_rewritten: bool = False
    retrieval_mode: str = "hybrid"
    rerank_applied: bool = False
    pipeline: str = "custom"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_context_block(results: list[SearchResult]) -> str:
    """Format retrieved chunks into an untrusted-data framed context block."""
    if not results:
        return "No relevant documents were found."

    sections: list[str] = []
    for i, r in enumerate(results, 1):
        pages = ", ".join(str(p) for p in r.page_numbers)
        safe_content = sanitize_retrieved_chunk(r.content)
        sections.append(
            f"[Source {i}] Document: {r.document_name} | Pages: {pages}\n"
            f"{safe_content}"
        )
    return wrap_untrusted_context("\n\n---\n\n".join(sections))


def _build_rag_user_message(query: str, context: str) -> str:
    """Build the user message that includes context + question."""
    return (
        f"CONTEXT:\n{context}\n\n"
        f"---\n\n"
        f"QUESTION: {query}"
    )


def _results_to_sources(results: list[SearchResult]) -> list[SourceReference]:
    """Convert search results into source references."""
    sources: list[SourceReference] = []
    seen = set()
    for r in results:
        key = (r.document_name, tuple(r.page_numbers))
        if key in seen:
            continue
        seen.add(key)
        sources.append(SourceReference(
            document_name=r.document_name,
            page_numbers=r.page_numbers,
            chunk_preview=r.content[:200] + "..." if len(r.content) > 200 else r.content,
            relevance_score=round(1.0 - r.distance, 4),
        ))
    return sources


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def rag_search(
    query: str,
    top_k: int | None = None,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    user_id: str | None = None,
    retrieval_mode: RetrievalMode = "hybrid",
    enable_reranking: bool = False,
    rerank_method: RerankMethod = "llm",
) -> list[SearchResult]:
    """
    Search for relevant document chunks with advanced options (hybrid, dense, reranking).
    """
    k = top_k or RAG_TOP_K

    if retrieval_mode == "dense":
        query_embedding = await generate_embedding(query)
        results = search_similar(
            query_embedding=query_embedding,
            top_k=k,
            document_id=document_id,
            document_name=document_name,
            page_number=page_number,
            user_id=user_id,
        )
    elif retrieval_mode == "sparse":
        results = retrieve_sparse(
            query=query,
            top_k=k,
            document_id=document_id,
            document_name=document_name,
            page_number=page_number,
            user_id=user_id,
        )
    elif retrieval_mode == "hybrid":
        results = await retrieve_hybrid(
            query=query,
            top_k=k,
            document_id=document_id,
            document_name=document_name,
            page_number=page_number,
            user_id=user_id,
        )
    else:
        # Fallback to hybrid
        results = await retrieve_hybrid(
            query=query,
            top_k=k,
            document_id=document_id,
            document_name=document_name,
            page_number=page_number,
            user_id=user_id,
        )

    # Optional Reranking
    if enable_reranking and results:
        results = await rerank_results(
            query=query,
            candidates=results,
            top_k=k,
            method=rerank_method,
        )

    return results


async def rag_query(
    query: str,
    top_k: int | None = None,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    user_id: str | None = None,
    retrieval_mode: RetrievalMode = "hybrid",
    enable_query_rewriting: bool = False,
    enable_reranking: bool = False,
    rerank_method: RerankMethod = "llm",
    conversation_history: Sequence[Message] | None = None,
    pipeline: str | None = None,
) -> RAGResponse:
    """
    Execute full Advanced RAG pipeline: rewrite → retrieve (hybrid/dense) → rerank → generate.
    Supports selectable pipeline implementations: 'custom' or 'langchain'.
    """
    from app import config
    selected_pipeline = pipeline or getattr(config, "RAG_PIPELINE", "custom")

    # If LangChain pipeline selected, route to LangChain RAG
    if selected_pipeline == "langchain":
        from app.langchain_rag import langchain_rag_query
        lc_response = await langchain_rag_query(
            query=query,
            top_k=top_k,
            document_id=document_id,
            document_name=document_name,
            page_number=page_number,
            user_id=user_id,
            conversation_history=conversation_history,
        )
        lc_response.pipeline = "langchain"
        return lc_response

    effective_query = query
    was_rewritten = False

    # 1. Query Rewriting if requested or if history is present and rewriting enabled
    if enable_query_rewriting and conversation_history:
        rewritten, was_rewritten = await rewrite_query(
            query=query,
            conversation_history=conversation_history,
        )
        if was_rewritten:
            effective_query = rewritten

    # 2. Retrieve chunks
    results = await rag_search(
        query=effective_query,
        top_k=top_k,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        user_id=user_id,
        retrieval_mode=retrieval_mode,
        enable_reranking=enable_reranking,
        rerank_method=rerank_method,
    )

    if not results:
        return RAGResponse(
            answer="I could not find any relevant information in the uploaded documents. "
                   "Please make sure documents have been uploaded before asking questions.",
            model="",
            sources=[],
            context_chunks_used=0,
            query=query,
            rewritten_query=effective_query if was_rewritten else None,
            was_rewritten=was_rewritten,
            retrieval_mode=retrieval_mode,
            rerank_applied=enable_reranking,
        )

    # 3. Build context and prompt
    context = _build_context_block(results)
    user_message = _build_rag_user_message(effective_query, context)

    # 4. Generate answer
    try:
        answer_text, model_used = await generate_response(
            user_message=user_message,
            system_prompt=RAG_SYSTEM_PROMPT,
        )
    except Exception as exc:
        logger.error("RAG generation failed: %s", exc)
        raise RuntimeError(f"Failed to generate RAG response: {exc}") from exc

    # 5. Extract sources
    sources = _results_to_sources(results)

    return RAGResponse(
        answer=answer_text,
        model=model_used,
        sources=sources,
        context_chunks_used=len(results),
        query=query,
        rewritten_query=effective_query if was_rewritten else None,
        was_rewritten=was_rewritten,
        retrieval_mode=retrieval_mode,
        rerank_applied=enable_reranking,
    )


async def rag_query_stream(
    query: str,
    top_k: int | None = None,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    user_id: str | None = None,
    retrieval_mode: RetrievalMode = "hybrid",
    enable_query_rewriting: bool = False,
    enable_reranking: bool = False,
    rerank_method: RerankMethod = "llm",
    conversation_history: Sequence[Message] | None = None,
    pipeline: str | None = None,
):
    """
    Async generator streaming RAG retrieval metadata/citations first,
    then LLM answer tokens, then completion metadata.
    """
    from app import config
    selected_pipeline = pipeline or getattr(config, "RAG_PIPELINE", "custom")

    if selected_pipeline == "langchain":
        resp = await rag_query(
            query=query,
            top_k=top_k,
            document_id=document_id,
            document_name=document_name,
            page_number=page_number,
            user_id=user_id,
            retrieval_mode=retrieval_mode,
            enable_query_rewriting=enable_query_rewriting,
            enable_reranking=enable_reranking,
            rerank_method=rerank_method,
            conversation_history=conversation_history,
            pipeline="langchain",
        )
        yield {
            "type": "metadata",
            "sources": [
                {
                    "document_name": s.document_name,
                    "page_numbers": s.page_numbers,
                    "chunk_preview": s.chunk_preview,
                    "relevance_score": s.relevance_score,
                }
                for s in resp.sources
            ],
            "retrieval_mode": resp.retrieval_mode,
            "rerank_applied": resp.rerank_applied,
            "was_rewritten": resp.was_rewritten,
            "rewritten_query": resp.rewritten_query,
            "pipeline": "langchain",
            "context_chunks_used": resp.context_chunks_used,
            "model": resp.model,
        }
        yield {"type": "token", "token": resp.answer}
        yield {"type": "done"}
        return

    effective_query = query
    was_rewritten = False
    if enable_query_rewriting and conversation_history:
        rewritten, was_rewritten = await rewrite_query(
            query=query,
            conversation_history=conversation_history,
        )
        if was_rewritten:
            effective_query = rewritten

    results = await rag_search(
        query=effective_query,
        top_k=top_k,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        user_id=user_id,
        retrieval_mode=retrieval_mode,
        enable_reranking=enable_reranking,
        rerank_method=rerank_method,
    )

    sources = _results_to_sources(results)
    active_model = config.LLM_MODEL if config.LLM_PROVIDER != "ollama" else config.OLLAMA_MODEL

    yield {
        "type": "metadata",
        "sources": [
            {
                "document_name": s.document_name,
                "page_numbers": s.page_numbers,
                "chunk_preview": s.chunk_preview,
                "relevance_score": s.relevance_score,
            }
            for s in sources
        ],
        "retrieval_mode": retrieval_mode,
        "rerank_applied": enable_reranking,
        "was_rewritten": was_rewritten,
        "rewritten_query": effective_query if was_rewritten else None,
        "pipeline": "custom",
        "context_chunks_used": len(results),
        "model": active_model,
    }

    if not results:
        yield {
            "type": "token",
            "token": "I could not find any relevant information in the uploaded documents. Please make sure documents have been uploaded before asking questions.",
        }
        yield {"type": "done"}
        return

    context = _build_context_block(results)
    user_message = _build_rag_user_message(effective_query, context)

    async for token in generate_response_stream(
        user_message=user_message,
        system_prompt=RAG_SYSTEM_PROMPT,
    ):
        yield {"type": "token", "token": token}

    yield {"type": "done"}
