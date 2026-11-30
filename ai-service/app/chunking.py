"""
Text chunking module.

WHY CHUNKING IS NECESSARY
--------------------------
LLMs have limited context windows, and embedding models produce a single
vector for each input text. If we embedded entire documents as one vector:

1. **Lost detail** — a single vector cannot capture every idea in a 50-page
   report, so similarity search would miss relevant paragraphs.
2. **Context overflow** — sending a full document as "retrieved context"
   may exceed the LLM's context window (or waste most of it on irrelevant
   text).
3. **Poor relevance** — a small relevant paragraph buried in a large
   document would be diluted by surrounding unrelated text.

Chunking solves this by splitting documents into small, overlapping
segments so that:
* Each chunk is small enough to produce a *focused* embedding.
* Overlap prevents information loss at chunk boundaries.
* The retriever can surface only the most relevant chunks.

Design decisions
----------------
* Chunk by **character count** with configurable ``chunk_size`` and
  ``overlap``.
* We split on sentence boundaries when possible, falling back to word
  boundaries, to avoid cutting mid-word.
* Guaranteed forward progress: chunks are formed without any risk of
  infinite loops or stalled pointers.
* Every chunk carries its **source document name** and **page number(s)**
  so citations can be generated downstream.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from app.document_processor import DocumentText

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TextChunk:
    """A chunk of text with provenance metadata."""
    chunk_id: str                 # unique identifier
    content: str                  # the actual text
    document_name: str            # source file name
    page_numbers: list[int]       # pages this chunk spans
    chunk_index: int              # 0-based position within the document
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Sentence-aware splitting helper
# ---------------------------------------------------------------------------

_SENTENCE_ENDINGS = re.compile(r'(?<=[.!?])\s+')


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences (best-effort)."""
    parts = _SENTENCE_ENDINGS.split(text)
    return [s.strip() for s in parts if s.strip()]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_document(
    doc: DocumentText,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    document_id: str | None = None,
) -> list[TextChunk]:
    """
    Split a ``DocumentText`` into overlapping chunks.

    Parameters
    ----------
    doc : DocumentText
        Extraction result from :mod:`document_processor`.
    chunk_size : int
        Target maximum characters per chunk.
    chunk_overlap : int
        Number of overlapping characters between consecutive chunks.
    document_id : str | None
        Optional ID prefix for chunk IDs. Falls back to the filename.

    Returns
    -------
    list[TextChunk]
        Ordered list of chunks with metadata.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    doc_id = document_id or doc.filename

    # 1. Break text into atomic segments (sentences or word-wrapped pieces)
    raw_segments: list[tuple[str, int]] = []
    for page in doc.pages:
        if not page.content.strip():
            continue
        sentences = _split_into_sentences(page.content)
        if not sentences:
            sentences = [page.content.strip()]
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            # If a single sentence is longer than chunk_size, split by words
            if len(s) > chunk_size:
                words = s.split()
                sub_part = ""
                for w in words:
                    candidate = (sub_part + " " + w).strip() if sub_part else w
                    if len(candidate) <= chunk_size:
                        sub_part = candidate
                    else:
                        if sub_part:
                            raw_segments.append((sub_part, page.page_number))
                        sub_part = w
                if sub_part:
                    raw_segments.append((sub_part, page.page_number))
            else:
                raw_segments.append((s, page.page_number))

    if not raw_segments:
        logger.warning("No text segments to chunk from '%s'", doc.filename)
        return []

    # 2. Group segments into chunks with overlap
    chunks: list[TextChunk] = []
    start_idx = 0
    chunk_index = 0
    n = len(raw_segments)

    while start_idx < n:
        current_text = ""
        current_pages: set[int] = set()
        end_idx = start_idx

        # Accumulate until chunk_size
        while end_idx < n:
            text, page_num = raw_segments[end_idx]
            candidate = (current_text + " " + text).strip() if current_text else text
            if len(candidate) <= chunk_size or end_idx == start_idx:
                current_text = candidate
                current_pages.add(page_num)
                end_idx += 1
            else:
                break

        chunks.append(TextChunk(
            chunk_id=f"{doc_id}::chunk-{chunk_index}",
            content=current_text,
            document_name=doc.filename,
            page_numbers=sorted(current_pages),
            chunk_index=chunk_index,
        ))
        chunk_index += 1

        if end_idx >= n:
            break

        # Calculate next start_idx for overlap
        overlap_len = 0
        rewind_idx = end_idx - 1
        while rewind_idx > start_idx and overlap_len < chunk_overlap:
            overlap_len += len(raw_segments[rewind_idx][0])
            if overlap_len >= chunk_overlap:
                break
            rewind_idx -= 1

        # Guaranteed forward progress: next start_idx MUST be strictly > start_idx
        start_idx = max(start_idx + 1, rewind_idx)

    logger.info(
        "Chunked '%s' into %d chunks (size=%d, overlap=%d)",
        doc.filename, len(chunks), chunk_size, chunk_overlap,
    )
    return chunks
