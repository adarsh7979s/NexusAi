"""
LangChain Document Loader & Text Splitter integration module.

Provides:
1. LangChain-compatible PDF loading via PyPDFLoader.
2. RecursiveCharacterTextSplitter integration with configurable chunk_size, overlap, and separators.
3. Comparison utilities to benchmark framework loaders vs custom sentence-aware chunking.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chunking import TextChunk, chunk_document
from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.document_processor import DocumentText, extract_text_from_pdf

logger = logging.getLogger(__name__)


def load_pdf_with_langchain(
    file_path: Path | str,
    document_id: str | None = None,
) -> list[Document]:
    """
    Load a PDF file using LangChain's PyPDFLoader and normalize metadata.
    """
    path_obj = Path(file_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    loader = PyPDFLoader(str(path_obj))
    docs = loader.load()

    doc_id = document_id or path_obj.stem
    doc_name = path_obj.name

    # Normalize metadata to match Nexus AI standards (1-based page numbers)
    for doc in docs:
        zero_page = doc.metadata.get("page", 0)
        doc.metadata["page_number"] = zero_page + 1
        doc.metadata["document_name"] = doc_name
        doc.metadata["document_id"] = doc_id

    return docs


def split_documents_with_langchain(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    document_id: str | None = None,
) -> list[TextChunk]:
    """
    Split LangChain Documents using RecursiveCharacterTextSplitter and
    convert to Nexus AI TextChunk objects for vector store compatibility.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    lc_chunks = splitter.split_documents(documents)

    text_chunks: list[TextChunk] = []
    for idx, doc in enumerate(lc_chunks):
        p_num = doc.metadata.get("page_number", doc.metadata.get("page", 0) + 1)
        doc_name = doc.metadata.get("document_name", "unknown")
        d_id = document_id or doc.metadata.get("document_id", "doc")

        chunk_id = f"{d_id}::lc-chunk-{idx}"
        text_chunks.append(TextChunk(
            chunk_id=chunk_id,
            content=doc.page_content,
            document_name=doc_name,
            page_numbers=[p_num],
            chunk_index=idx,
            metadata={
                **doc.metadata,
                "splitter": "RecursiveCharacterTextSplitter",
                "document_id": d_id,
            },
        ))

    return text_chunks


def compare_document_processors(file_path: Path | str) -> dict:
    """
    Compare custom PDF extraction + sentence-aware chunking vs
    LangChain PyPDFLoader + RecursiveCharacterTextSplitter.
    """
    path_obj = Path(file_path)

    # 1. Custom pipeline
    custom_doc = extract_text_from_pdf(path_obj)
    custom_chunks = chunk_document(custom_doc, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    # 2. LangChain pipeline
    lc_docs = load_pdf_with_langchain(path_obj)
    lc_chunks = split_documents_with_langchain(lc_docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    custom_lens = [len(c.content) for c in custom_chunks]
    lc_lens = [len(c.content) for c in lc_chunks]

    return {
        "file": path_obj.name,
        "custom": {
            "total_chunks": len(custom_chunks),
            "avg_chunk_len": round(sum(custom_lens) / len(custom_lens), 1) if custom_lens else 0,
            "min_chunk_len": min(custom_lens) if custom_lens else 0,
            "max_chunk_len": max(custom_lens) if custom_lens else 0,
            "cross_page_chunks": sum(1 for c in custom_chunks if len(c.page_numbers) > 1),
        },
        "langchain": {
            "total_chunks": len(lc_chunks),
            "avg_chunk_len": round(sum(lc_lens) / len(lc_lens), 1) if lc_lens else 0,
            "min_chunk_len": min(lc_lens) if lc_lens else 0,
            "max_chunk_len": max(lc_lens) if lc_lens else 0,
            "cross_page_chunks": sum(1 for c in lc_chunks if len(c.page_numbers) > 1),
        },
    }
