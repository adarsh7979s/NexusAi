"""
LLM integration module — Ollama client wrapper.

This module is the **only** place that talks to the Ollama service.
Everything else in the app imports :func:`generate_response` or
:func:`generate_response_stream` and doesn't need to know which LLM
provider is behind the curtain.

Error handling strategy
-----------------------
* ``ConnectionError``  → Ollama is not running / unreachable.
* ``ResponseError``    → model not found, bad request, etc.
* Unexpected errors    → re-raised so FastAPI returns 500 with detail.
"""

from __future__ import annotations

import logging
from typing import AsyncIterator

from ollama import AsyncClient, ResponseError

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT, DEFAULT_SYSTEM_PROMPT
from app.schemas import Message, Role

logger = logging.getLogger(__name__)


def _get_client() -> AsyncClient:
    """Create a fresh async Ollama client (lightweight; no connection pool)."""
    return AsyncClient(
        host=OLLAMA_BASE_URL,
        timeout=OLLAMA_TIMEOUT,
    )


def _build_messages(
    user_message: str,
    conversation_history: list[Message] | None = None,
    system_prompt: str | None = None,
) -> list[dict]:
    """
    Assemble the message list sent to the model.

    Order: system prompt → history → latest user message.
    """
    prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
    messages: list[dict] = [{"role": "system", "content": prompt}]

    if conversation_history:
        for msg in conversation_history:
            messages.append({"role": msg.role.value, "content": msg.content})

    messages.append({"role": "user", "content": user_message})
    return messages


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

async def check_ollama_connection() -> bool:
    """Return True if the Ollama server responds to a simple request."""
    try:
        client = _get_client()
        await client.list()
        return True
    except Exception as exc:
        logger.warning("Ollama connection check failed: %s", exc)
        return False


async def check_model_available(model: str | None = None) -> bool:
    """Return True if *model* (default: configured model) is available."""
    target = model or OLLAMA_MODEL
    try:
        client = _get_client()
        response = await client.list()
        available_models = [m.model for m in response.models]
        return any(
            target == m or target == m.split(":")[0] or f"{target}:latest" == m
            for m in available_models
        )
    except Exception as exc:
        logger.warning("Model availability check failed: %s", exc)
        return False


async def generate_response(
    user_message: str,
    conversation_history: list[Message] | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """
    Generate a complete (non-streaming) response.

    Returns
    -------
    tuple[str, str]
        ``(response_text, model_name)``

    Raises
    ------
    ConnectionError
        If Ollama is unreachable.
    ValueError
        If the requested model is not found.
    RuntimeError
        On any other unexpected failure.
    """
    target_model = model or OLLAMA_MODEL
    messages = _build_messages(user_message, conversation_history, system_prompt)

    try:
        client = _get_client()
        result = await client.chat(model=target_model, messages=messages, stream=False)
        content = result.message.content
        return content, target_model

    except ConnectionError as exc:
        logger.error("Cannot reach Ollama at %s: %s", OLLAMA_BASE_URL, exc)
        raise ConnectionError(
            f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running."
        ) from exc

    except ResponseError as exc:
        logger.error("Ollama response error: %s", exc)
        if "not found" in str(exc).lower():
            raise ValueError(
                f"Model '{target_model}' not found. "
                f"Pull it with: ollama pull {target_model}"
            ) from exc
        raise RuntimeError(f"Ollama error: {exc}") from exc

    except Exception as exc:
        logger.error("Unexpected LLM error: %s", exc)
        raise RuntimeError(f"Unexpected error while generating response: {exc}") from exc


async def generate_response_stream(
    user_message: str,
    conversation_history: list[Message] | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
) -> AsyncIterator[str]:
    """
    Yield response tokens one chunk at a time (Server-Sent Events style).

    Raises the same exceptions as :func:`generate_response`.
    """
    target_model = model or OLLAMA_MODEL
    messages = _build_messages(user_message, conversation_history, system_prompt)

    try:
        client = _get_client()
        stream = await client.chat(model=target_model, messages=messages, stream=True)

        async for chunk in stream:
            token = chunk.message.content
            if token:
                yield token

    except ConnectionError as exc:
        logger.error("Cannot reach Ollama at %s: %s", OLLAMA_BASE_URL, exc)
        raise ConnectionError(
            f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running."
        ) from exc

    except ResponseError as exc:
        logger.error("Ollama response error: %s", exc)
        if "not found" in str(exc).lower():
            raise ValueError(
                f"Model '{target_model}' not found. "
                f"Pull it with: ollama pull {target_model}"
            ) from exc
        raise RuntimeError(f"Ollama error: {exc}") from exc

    except Exception as exc:
        logger.error("Unexpected LLM streaming error: %s", exc)
        raise RuntimeError(f"Unexpected error during streaming: {exc}") from exc
