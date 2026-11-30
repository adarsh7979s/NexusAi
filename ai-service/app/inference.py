"""
Configurable Inference Provider Layer (Part 6).

Decouples Nexus AI's RAG, LangChain, and LangGraph pipelines from any single
inference backend. Supports:
1. "ollama"            — Local Ollama server (default for local dev & GPU hosts).
2. "openai_compatible" — Hosted OpenAI-compatible APIs (Groq, OpenRouter, Together, vLLM, OpenAI).
3. "demo"              — Deterministic local/offline demonstration fallback when no live LLM is attached.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from typing import AsyncIterator

import httpx

from app import config

logger = logging.getLogger(__name__)


def _active_llm_model(model: str | None = None) -> str:
    if model:
        return model
    return config.LLM_MODEL if config.LLM_PROVIDER != "ollama" else config.OLLAMA_MODEL


def _active_embed_model(model: str | None = None) -> str:
    if model:
        return model
    return config.EMBED_MODEL if config.EMBED_PROVIDER != "ollama" else config.OLLAMA_EMBED_MODEL


# ---------------------------------------------------------------------------
# OpenAI-Compatible Adapter (Groq / OpenRouter / Together / vLLM / OpenAI)
# ---------------------------------------------------------------------------

async def openai_compatible_chat(
    messages: list[dict],
    model: str | None = None,
    temperature: float = 0.2,
) -> tuple[str, str]:
    """Call an OpenAI-compatible /chat/completions endpoint via httpx."""
    target_model = _active_llm_model(model)
    base_url = config.LLM_BASE_URL.rstrip("/")
    if not base_url:
        raise ConnectionError("LLM_BASE_URL is required when LLM_PROVIDER=openai_compatible")

    headers = {"Content-Type": "application/json"}
    if config.LLM_API_KEY:
        headers["Authorization"] = f"Bearer {config.LLM_API_KEY}"

    payload = {
        "model": target_model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=config.OLLAMA_TIMEOUT) as client:
        resp = await client.post(f"{base_url}/chat/completions", json=payload, headers=headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"Inference provider returned HTTP {resp.status_code}")
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return content, target_model


async def openai_compatible_chat_stream(
    messages: list[dict],
    model: str | None = None,
    temperature: float = 0.2,
) -> AsyncIterator[str]:
    """Stream tokens from an OpenAI-compatible SSE /chat/completions endpoint."""
    target_model = _active_llm_model(model)
    base_url = config.LLM_BASE_URL.rstrip("/")
    if not base_url:
        raise ConnectionError("LLM_BASE_URL is required when LLM_PROVIDER=openai_compatible")

    headers = {"Content-Type": "application/json"}
    if config.LLM_API_KEY:
        headers["Authorization"] = f"Bearer {config.LLM_API_KEY}"

    payload = {
        "model": target_model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }

    async with httpx.AsyncClient(timeout=config.OLLAMA_TIMEOUT) as client:
        async with client.stream("POST", f"{base_url}/chat/completions", json=payload, headers=headers) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"Inference provider returned HTTP {resp.status_code}")
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    parsed = json.loads(data_str)
                    delta = parsed["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        yield delta
                except Exception:
                    continue


async def openai_compatible_embed(text: str, model: str | None = None) -> list[float]:
    """Call an OpenAI-compatible /embeddings endpoint."""
    target_model = _active_embed_model(model)
    base_url = (config.EMBED_BASE_URL or config.LLM_BASE_URL).rstrip("/")
    if not base_url:
        raise ConnectionError("EMBED_BASE_URL is required when EMBED_PROVIDER=openai_compatible")

    headers = {"Content-Type": "application/json"}
    api_key = config.EMBED_API_KEY or config.LLM_API_KEY
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    async with httpx.AsyncClient(timeout=config.OLLAMA_TIMEOUT) as client:
        resp = await client.post(
            f"{base_url}/embeddings",
            json={"model": target_model, "input": text},
            headers=headers,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Embedding provider returned HTTP {resp.status_code}")
        data = resp.json()
        return data["data"][0]["embedding"]


async def check_openai_compatible_health() -> bool:
    """Verify reachability of configured OpenAI-compatible endpoint."""
    base_url = config.LLM_BASE_URL.rstrip("/")
    if not base_url:
        return False
    headers = {}
    if config.LLM_API_KEY:
        headers["Authorization"] = f"Bearer {config.LLM_API_KEY}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{base_url}/models", headers=headers)
            return resp.status_code < 400
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Deterministic Demo Mode Adapter (for CPU-only public demo environments)
# ---------------------------------------------------------------------------

def demo_embed_text(text: str, dim: int | None = None) -> list[float]:
    """
    Generate a deterministic, L2-normalized dense vector via feature hashing
    for offline/CPU-only demo mode without external APIs.
    """
    dimensions = dim or config.EMBED_DIMENSIONS
    vec = [0.0] * dimensions
    tokens = re.findall(r"[a-zA-Z0-9_\$-]+", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dimensions
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def demo_generate_response(messages: list[dict]) -> tuple[str, str]:
    """
    Generate an extractive, grounded demo answer when LLM_PROVIDER=demo.
    Never invents citations; extracts matching lines from provided context.
    """
    user_msg = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_msg = m.get("content", "")
            break

    if "<untrusted_document_context>" in user_msg or "CONTEXT:" in user_msg:
        # Extractive summary from retrieved sources
        sources = re.findall(
            r"\[Source \d+\] Document: ([^\n|]+) \| Pages?: ([^\n]+)\n(.*?)(?=\n---|\n</untrusted_document_context>|$)",
            user_msg,
            flags=re.DOTALL,
        )
        if not sources:
            return (
                "I could not find the answer in the provided documents.",
                "demo-extractive-fallback",
            )
        bullets = []
        for doc_name, pages, snippet in sources[:3]:
            clean_snip = " ".join(snippet.strip().split())[:280]
            bullets.append(f"- {clean_snip} (Document: {doc_name.strip()}, Page: {pages.strip()})")
        answer = (
            "[Demo Mode — Extractive Grounded Summary]\n"
            "Based on the retrieved enterprise documents:\n" + "\n".join(bullets)
        )
        return answer, "demo-extractive-fallback"

    return (
        "[Demo Mode] Nexus AI is running in demonstration fallback mode without a live LLM GPU host. "
        "Upload PDFs or switch to Document RAG / Agentic mode to test hybrid retrieval, citations, calculator, and LangGraph workflows.",
        "demo-extractive-fallback",
    )
