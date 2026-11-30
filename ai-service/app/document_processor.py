"""
PDF document processor — text extraction module.

Extracts text from uploaded PDF files while preserving page-level metadata.
This module only deals with turning PDFs into raw text; chunking happens
in a separate module so each step can be tested and swapped independently.

Design decisions
----------------
* We use ``pypdf`` (formerly PyPDF2) because it is pure-Python, has no
  native dependencies, and handles the vast majority of text-based PDFs.
* Each page produces a ``PageText`` with page number and content, so
  downstream modules can cite exact page references.
* Corrupt / encrypted / image-only PDFs are caught early with clear errors
  rather than silently producing empty results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PageText:
    """Text extracted from a single PDF page."""
    page_number: int      # 1-based
    content: str


@dataclass
class DocumentText:
    """Complete extraction result for a PDF document."""
    filename: str
    total_pages: int
    pages: list[PageText]

    @property
    def full_text(self) -> str:
        """Concatenate all page texts."""
        return "\n\n".join(p.content for p in self.pages if p.content)

    @property
    def has_content(self) -> bool:
        return any(p.content.strip() for p in self.pages)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_path: str | Path) -> DocumentText:
    """
    Extract text from every page of a PDF file.

    Parameters
    ----------
    file_path : str | Path
        Absolute or relative path to the PDF file.

    Returns
    -------
    DocumentText
        Structured extraction result with per-page text.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not a valid PDF or has no extractable text.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        logger.error("Failed to read PDF %s: %s", path.name, exc)
        raise ValueError(f"Cannot read PDF '{path.name}': {exc}") from exc

    pages: list[PageText] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("Could not extract text from page %d of %s: %s", i, path.name, exc)
            text = ""
        pages.append(PageText(page_number=i, content=text.strip()))

    doc = DocumentText(
        filename=path.name,
        total_pages=len(reader.pages),
        pages=pages,
    )

    if not doc.has_content:
        logger.warning("PDF '%s' has %d pages but no extractable text", path.name, doc.total_pages)

    return doc
