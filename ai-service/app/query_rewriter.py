"""
Query Rewriting module.

Uses the local Ollama LLM to rewrite ambiguous or contextual follow-up questions
into clear, standalone search queries by resolving pronouns, elliptical references,
and conversational context.

Example:
    History:
        User: "Tell me about Project Orion."
        Assistant: "Project Orion is NexusCorp's enterprise agentic platform launched in Q3."
    Current query:
        "Where is its engineering center?"
    Rewritten query:
        "Where is the engineering center for Project Orion located?"
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from ollama import AsyncClient

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
from app.schemas import Message

logger = logging.getLogger(__name__)

# System prompt for query reformulation
QUERY_REWRITE_SYSTEM_PROMPT = (
    "You are an expert search query reformulation assistant. "
    "Given a conversation history and a user's latest follow-up question, rewrite the question "
    "into a single, standalone search query that resolves all pronouns (it, that, they, its, their, this, there) "
    "and includes necessary entity names and subjects from the conversation.\n\n"
    "Strict Rules:\n"
    "1. Output ONLY the rewritten search query. No explanations, no quotes, no conversational filler.\n"
    "2. Do NOT answer the question.\n"
    "3. If the question is already clear, specific, and self-contained, return it unchanged.\n"
    "4. Preserve the user's exact informational intent."
)

# Common indicators of conversational dependency
_PRONOUN_PATTERN = re.compile(
    r"\b(it|its|they|them|their|theirs|this|that|these|those|he|him|his|she|her|hers|there|here|the company|the project|the platform|the document)\b",
    re.IGNORECASE,
)

_ELLIPTICAL_START = re.compile(r"^(why|where|when|who|how|what about|how about|which|and)\b", re.IGNORECASE)
_IDENTIFIER_PATTERN = re.compile(r"\b[A-Z0-9]{2,}[-_][A-Z0-9_-]+\b")


def _needs_rewriting(query: str, history: Sequence[Message] | None) -> bool:
    """
    Check heuristics to avoid unnecessary LLM calls when query is already standalone.
    """
    if not history or len(history) == 0:
        return False

    q_clean = query.strip()
    if not q_clean:
        return False

    # If the query contains pronouns or referential expressions, it needs context resolution
    if _PRONOUN_PATTERN.search(q_clean):
        return True

    # If the query contains an explicit technical identifier or document code (e.g. SEC-POL-2024-V3),
    # it is already specific and standalone
    if _IDENTIFIER_PATTERN.search(q_clean):
        return False

    # If the query is an elliptical follow-up (e.g. "why?", "where?", "when?", "how so?"), it needs context
    if len(q_clean.split()) <= 3 and _ELLIPTICAL_START.search(q_clean):
        return True

    return False


async def rewrite_query(
    query: str,
    conversation_history: Sequence[Message] | None = None,
    model: str | None = None,
    force: bool = False,
) -> tuple[str, bool]:
    """
    Rewrite a query into a standalone query using conversation context.

    Parameters
    ----------
    query : str
        The user's latest question.
    conversation_history : Sequence[Message] | None
        Previous conversational turns.
    model : str | None
        Ollama model to use for rewriting (defaults to configured model).
    force : bool
        If True, skip heuristic check and always run the rewrite prompt.

    Returns
    -------
    tuple[str, bool]
        (rewritten_query, was_rewritten)
    """
    if not force and not _needs_rewriting(query, conversation_history):
        return query, False

    target_model = model or OLLAMA_MODEL

    # Format conversation history
    history_lines: list[str] = []
    if conversation_history:
        for m in conversation_history[-6:]:  # last 3 turns
            role_val = m.role.value if hasattr(m.role, "value") else str(m.role)
            role_label = "User" if role_val == "user" else "Assistant"
            history_lines.append(f"{role_label}: {m.content}")

    context_str = "\n".join(history_lines) if history_lines else "None"
    user_prompt = (
        f"Conversation History:\n{context_str}\n\n"
        f"Follow-up Question: {query}\n\n"
        f"Standalone Search Query:"
    )

    try:
        from app import config
        if config.LLM_PROVIDER != "ollama":
            from app.llm import generate_response
            rewritten_raw, _ = await generate_response(
                user_message=user_prompt,
                system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
                model=target_model,
            )
            rewritten = rewritten_raw.strip().strip('"').strip("'")
        else:
            client = AsyncClient(host=OLLAMA_BASE_URL, timeout=OLLAMA_TIMEOUT)
            result = await client.chat(
                model=target_model,
                messages=[
                    {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
            )

            rewritten = result.message.content.strip().strip('"').strip("'")

        # Basic sanity checks on rewritten output
        if not rewritten or len(rewritten) < 3:
            logger.info("Rewriter produced empty or invalid output; keeping original")
            return query, False

        # If model hallucinated conversational preamble like "Here is the query:" or "Standalone Query:"
        if ":" in rewritten:
            prefix, rest = rewritten.split(":", 1)
            lower_prefix = prefix.lower().strip()
            if any(marker in lower_prefix for marker in ["query", "search", "question", "here is", "rewritten", "standalone"]) and len(prefix.split()) <= 5:
                rewritten = rest.strip().strip('"').strip("'")

        # If identical to original (ignoring case/punctuation)
        if rewritten.lower().strip("?.! ") == query.lower().strip("?.! "):
            return query, False

        logger.info("Rewrote query: '%s' -> '%s'", query, rewritten)
        return rewritten, True

    except Exception as exc:
        logger.warning("Query rewriting failed: %s; using original query", exc)
        return query, False
