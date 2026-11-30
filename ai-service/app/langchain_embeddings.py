"""
LangChain Embeddings adapter module.

Provides LangChain-compatible OllamaEmbeddings and empirical verification
tools confirming full mathematical compatibility with custom embeddings.
"""

from __future__ import annotations

import logging
import math

from langchain_ollama import OllamaEmbeddings

from app.config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL
from app.embeddings import generate_embedding as custom_generate_embedding

logger = logging.getLogger(__name__)


def get_langchain_embeddings(model: str | None = None) -> OllamaEmbeddings:
    """Return an OllamaEmbeddings instance configured for local inference."""
    target_model = model or OLLAMA_EMBED_MODEL
    return OllamaEmbeddings(
        base_url=OLLAMA_BASE_URL,
        model=target_model,
    )


async def compare_embeddings(text: str, model: str | None = None) -> dict:
    """
    Compare custom nomic-embed-text embedding with LangChain OllamaEmbeddings.

    Returns comparison dictionary with dimensions and cosine similarity.
    """
    target_model = model or OLLAMA_EMBED_MODEL
    lc_embeddings = get_langchain_embeddings(model=target_model)

    v_custom = await custom_generate_embedding(text, model=target_model)
    v_langchain = await lc_embeddings.aembed_query(text)

    dot = sum(a * b for a, b in zip(v_custom, v_langchain))
    norm_c = math.sqrt(sum(a * a for a in v_custom))
    norm_l = math.sqrt(sum(b * b for b in v_langchain))
    cosine_sim = dot / (norm_c * norm_l) if norm_c > 0 and norm_l > 0 else 0.0

    return {
        "text": text,
        "custom_dim": len(v_custom),
        "langchain_dim": len(v_langchain),
        "cosine_similarity": round(cosine_sim, 6),
        "are_compatible": len(v_custom) == len(v_langchain) and cosine_sim > 0.9999,
    }
