"""
Repeatable script to index the NexusCorp demonstration corpus directly into
ChromaDB + BM25 for a specified user_id (default: user_demo_nexusai) OR
via the running AI service.

Usage:
    python load_demo_corpus.py
    python load_demo_corpus.py --user-id user_demo_nexusai
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from pathlib import Path

from create_demo_corpus import generate_demo_corpus
from app import config
from app.chunking import chunk_document
from app.document_processor import extract_text_from_pdf
from app.embeddings import generate_embeddings_batch
from app.vector_store import document_exists, store_chunks


async def load_corpus(user_id: str) -> None:
    corpus_dir = Path(__file__).parent / "demo_corpus"
    pdf_paths = generate_demo_corpus(corpus_dir)

    print(f"Loading {len(pdf_paths)} demo PDFs for user_id='{user_id}' (provider={config.EMBED_PROVIDER})...")
    for pdf_path in pdf_paths:
        contents = pdf_path.read_bytes()
        file_hash = hashlib.sha256(contents).hexdigest()[:16]
        user_hash = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:8]
        document_id = f"{pdf_path.stem}_{user_hash}_{file_hash}"

        if document_exists(document_id, user_id=user_id):
            print(f"  [SKIP] Already indexed: {pdf_path.name} ({document_id})")
            continue

        doc_text = extract_text_from_pdf(pdf_path)
        doc_text.filename = pdf_path.name
        chunks = chunk_document(
            doc_text,
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            document_id=document_id,
        )
        embeddings = await generate_embeddings_batch([c.content for c in chunks])
        stored = store_chunks(chunks, embeddings, document_id=document_id, user_id=user_id)
        print(f"  [OK] Indexed {pdf_path.name}: {doc_text.total_pages} pages, {stored} chunks")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load NexusCorp enterprise demo PDFs")
    parser.add_argument("--user-id", default="user_demo_nexusai", help="Target tenant user_id")
    args = parser.parse_args()
    asyncio.run(load_corpus(args.user_id))


if __name__ == "__main__":
    main()
