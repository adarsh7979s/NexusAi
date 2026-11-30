"""
Reranker module.

Provides a post-retrieval reordering stage to score and re-rank candidate chunks
based on direct semantic relevance to the query.

Architecture & Approaches:
--------------------------
1. LLM Pointwise Reranking (Default):
   Sends candidates to the local Llama 3.2 3B model with a structured relevance
   scoring prompt (0-10 scale). Understands nuanced semantic relationships that
   bi-encoder embeddings or keyword matches might miss.
2. Cross-Scoring Lexical-Semantic Reranking:
   A lightweight, zero-latency fallback combining query term density, exact phrase
   matching, and proximity.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Literal

from ollama import AsyncClient

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
from app.vector_store import SearchResult

logger = logging.getLogger(__name__)

RerankMethod = Literal["llm", "cross_score"]

RERANK_SYSTEM_PROMPT = (
    "You are an expert search result relevance judge. "
    "Your job is to evaluate how relevant a text passage is to answering a user's question.\n"
    "Score the passage on a scale from 0 to 10:\n"
    "  10 = Directly and fully answers the question with specific facts.\n"
    "  7-9 = Highly relevant; contains partial answers or key facts.\n"
    "  4-6 = Broadly related topic, but does not directly answer.\n"
    "  0-3 = Irrelevant or unrelated.\n\n"
    "Output ONLY a JSON object with this exact format: {\"score\": <float between 0 and 10>, \"reason\": \"<short reason>\"}."
)


def _lexical_cross_score(query: str, content: str) -> float:
    """
    Fast, deterministic relevance score based on exact phrase, term density, and coverage.
    """
    q_lower = query.lower()
    c_lower = content.lower()

    score = 0.0

    # Exact full query match
    if q_lower in c_lower:
        score += 5.0

    # Individual term matches
    q_words = [w for w in re.findall(r"\w+", q_lower) if len(w) > 2]
    if q_words:
        matched = sum(1 for w in q_words if w in c_lower)
        coverage_ratio = matched / len(q_words)
        score += coverage_ratio * 4.0

        # Term frequency bonus
        total_freq = sum(c_lower.count(w) for w in q_words)
        freq_bonus = min(1.0, total_freq * 0.1)
        score += freq_bonus

    return min(10.0, score)


async def _score_candidate_with_llm(
    query: str,
    candidate: SearchResult,
    client: AsyncClient,
    model: str,
) -> float:
    """Score a single candidate passage using local Llama 3.2 3B."""
    passage_preview = candidate.content[:1200]
    prompt = (
        f"Question: {query}\n\n"
        f"Passage: {passage_preview}\n\n"
        f"Relevance JSON:"
    )

    try:
        response = await client.chat(
            model=model,
            messages=[
                {"role": "system", "content": RERANK_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            stream=False,
            format="json",
        )
        data = json.loads(response.message.content)
        raw_score = float(data.get("score", 5.0))
        return max(0.0, min(10.0, raw_score))
    except Exception as exc:
        logger.debug("LLM scoring failed for chunk %s: %s; falling back to lexical score", candidate.chunk_id, exc)
        return _lexical_cross_score(query, candidate.content)


async def rerank_results(
    query: str,
    candidates: list[SearchResult],
    top_k: int = 5,
    method: RerankMethod = "llm",
    model: str | None = None,
) -> list[SearchResult]:
    """
    Rerank retrieved candidates based on deep relevance scoring.

    Parameters
    ----------
    query : str
        User's search query.
    candidates : list[SearchResult]
        Initial candidate chunks from hybrid retrieval.
    top_k : int
        Number of reranked results to return.
    method : RerankMethod
        "llm" (pointwise Llama 3.2 3B) or "cross_score" (fast heuristic).
    model : str | None
        Ollama model name (defaults to configured model).

    Returns
    -------
    list[SearchResult]
        Reranked list sorted by relevance score descending.
    """
    if not candidates:
        return []

    # If only 1 candidate, no need to rerank
    if len(candidates) == 1:
        return candidates[:top_k]

    target_model = model or OLLAMA_MODEL
    scored_candidates: list[tuple[SearchResult, float]] = []

    if method == "llm":
        from app import config
        if config.LLM_PROVIDER != "ollama":
            for candidate in candidates:
                score = _lexical_cross_score(query, candidate.content)
                scored_candidates.append((candidate, score))
        else:
            client = AsyncClient(host=OLLAMA_BASE_URL, timeout=OLLAMA_TIMEOUT)
            for candidate in candidates:
                score = await _score_candidate_with_llm(
                    query=query,
                    candidate=candidate,
                    client=client,
                    model=target_model,
                )
                scored_candidates.append((candidate, score))
    else:
        # Fast cross-scoring
        for candidate in candidates:
            score = _lexical_cross_score(query, candidate.content)
            scored_candidates.append((candidate, score))

    # Sort descending by score
    scored_candidates.sort(key=lambda x: x[1], reverse=True)

    reranked: list[SearchResult] = []
    max_score = scored_candidates[0][1] if scored_candidates else 10.0
    for cand, score in scored_candidates[:top_k]:
        # Update distance so 1.0 - (score / 10.0)
        norm_distance = round(max(0.0, 1.0 - (score / 10.0)), 4)
        item = SearchResult(
            chunk_id=cand.chunk_id,
            content=cand.content,
            document_name=cand.document_name,
            page_numbers=cand.page_numbers,
            distance=norm_distance,
            metadata={
                **cand.metadata,
                "rerank_score": round(score, 2),
                "rerank_method": method,
            },
        )
        reranked.append(item)

    logger.info("Reranked %d candidates using method='%s'", len(candidates), method)
    return reranked
