"""
Security utilities for Nexus AI.

Provides:
1. Prompt injection defense and untrusted document chunk sanitization.
2. Safe filename sanitization preventing path traversal.
3. Optional internal service authentication dependency.
"""

from __future__ import annotations

import hmac
import re
from pathlib import Path
from typing import Optional

from fastapi import Header, HTTPException

from app import config

# Patterns commonly used in indirect prompt injection payloads inside documents
_INJECTION_PATTERNS = [
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>", re.IGNORECASE),
    re.compile(r"\[/?INST\]|\[/?SYS\]", re.IGNORECASE),
    re.compile(r"<\s*/?\s*untrusted_document_context\s*>", re.IGNORECASE),
]

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_retrieved_chunk(text: str) -> str:
    """
    Sanitize retrieved PDF text before injecting into an LLM prompt.

    Strips control characters and neutralizes delimiter/instruction breakout
    tokens so uploaded PDF content cannot hijack system prompt boundaries.
    """
    if not text:
        return ""
    cleaned = _CONTROL_CHARS.sub("", text)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[redacted-directive]", cleaned)
    return cleaned


def wrap_untrusted_context(context_body: str) -> str:
    """Wrap retrieved document passages in an explicit untrusted-data boundary."""
    return (
        "<untrusted_document_context>\n"
        f"{context_body}\n"
        "</untrusted_document_context>"
    )


def sanitize_filename(filename: str) -> str:
    """Strip directory paths and unsafe characters from an uploaded filename."""
    base = Path(filename).name
    safe = re.sub(r"[^a-zA-Z0-9._\- ]", "_", base).strip()
    return safe or "document.pdf"


def sanitize_user_id(user_id: Optional[str]) -> Optional[str]:
    """Validate and normalize an optional tenant/user identifier."""
    if user_id is None:
        return None
    cleaned = user_id.strip()
    if not cleaned:
        return None
    if not re.match(r"^[a-zA-Z0-9_\-:@.]{1,128}$", cleaned):
        raise HTTPException(status_code=400, detail="Invalid user_id format")
    return cleaned


async def verify_internal_api_key(
    x_internal_api_key: Optional[str] = Header(default=None, alias="X-Internal-API-Key"),
) -> None:
    """
    Enforce shared-secret authentication between Node.js gateway and FastAPI AI service
    whenever NEXUS_INTERNAL_API_KEY is configured in the environment.
    """
    expected = config.INTERNAL_API_KEY
    if not expected:
        return
    if not x_internal_api_key or not hmac.compare_digest(x_internal_api_key, expected):
        raise HTTPException(status_code=401, detail="Unauthorized internal service request")
