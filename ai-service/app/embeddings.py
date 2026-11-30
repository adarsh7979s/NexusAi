"""
Embedding generation module — Ollama embeddings.

Converts text (document chunks or user queries) into vector embeddings
using a locally running Ollama embedding model.  This module is the
single point of contact for all embedding operations.

Design decisions
----------------
* Uses ``nomic-embed-text`` via Ollama — a high-quality open embedding
  model that runs entirely locally.  No data ever leaves the machine.
* Batched embedding: chunks are embedded one at a time through the Ollama
  API (Ollama does not yet support batch embedding in a single call).
* Errors are caught per-chunk so one bad chunk doesn't fail the whole
  document.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ollama import AsyncClient, ResponseError

from app import config
from app.config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL, OLLAMA_TIMEOUT
from app.inference import (
    check_openai_compatible_health,
    demo_embed_text,
    openai_compatible_embed,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingResult:
    """An embedding vector paired with the text it represents."""
    text: str
    embedding: list[float]
    model: str


# ---------------------------------------------------------------------------
# Client helper
# ---------------------------------------------------------------------------

def _get_client() -> AsyncClient:
    return AsyncClient(host=OLLAMA_BASE_URL, timeout=OLLAMA_TIMEOUT)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def generate_embedding(
    text: str,
    model: str | None = None,
) -> list[float]:
    """
    Generate an embedding vector for a single piece of text.

    Parameters
    ----------
    text : str
        The text to embed.
    model : str | None
        Embedding model name (defaults to configured model).

    Returns
    -------
    list[float]
        The embedding vector.

    Raises
    ------
    ConnectionError
        If Ollama is unreachable.
    ValueError
        If the model is not found.
    RuntimeError
        On any other failure.
    """
    target_model = model or (config.EMBED_MODEL if config.EMBED_PROVIDER != "ollama" else OLLAMA_EMBED_MODEL)
    if config.EMBED_PROVIDER == "demo":
        return demo_embed_text(text)
    if config.EMBED_PROVIDER == "openai_compatible":
        return await openai_compatible_embed(text, model=target_model)

    try:
        client = _get_client()
        result = await client.embed(model=target_model, input=text)
        return result.embeddings[0]

    except ConnectionError as exc:
        raise ConnectionError(
            f"Cannot connect to Ollama at {OLLAMA_BASE_URL} for embeddings."
        ) from exc
    except ResponseError as exc:
        if "not found" in str(exc).lower():
            raise ValueError(
                f"Embedding model '{target_model}' not found. "
                f"Pull it with: ollama pull {target_model}"
            ) from exc
        raise RuntimeError(f"Embedding error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Unexpected embedding error: {exc}") from exc


async def generate_embeddings_batch(
    texts: list[str],
    model: str | None = None,
) -> list[list[float]]:
    """
    Generate embeddings for a list of texts.

    Returns a list of vectors in the same order as the input texts.
    If a single text fails, its embedding is set to an empty list and
    a warning is logged (the rest still succeed).
    """
    target_model = model or OLLAMA_EMBED_MODEL
    embeddings: list[list[float]] = []

    for i, text in enumerate(texts):
        try:
            vec = await generate_embedding(text, model=target_model)
            embeddings.append(vec)
        except Exception as exc:
            logger.warning("Failed to embed text %d/%d: %s", i + 1, len(texts), exc)
            embeddings.append([])

    return embeddings


async def check_embed_model_available(model: str | None = None) -> bool:
    """Return True if the configured embedding model is available."""
    if config.EMBED_PROVIDER == "demo":
        return True
    if config.EMBED_PROVIDER == "openai_compatible":
        return await check_openai_compatible_health()
    target = model or OLLAMA_EMBED_MODEL
    try:
        client = _get_client()
        response = await client.list()
        available = [m.model for m in response.models]
        return any(
            target == m or target == m.split(":")[0] or f"{target}:latest" == m
            for m in available
        )
    except Exception:
        return False
