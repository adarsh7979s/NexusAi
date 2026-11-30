"""Index all 3 evaluation documents into ChromaDB and BM25."""
import asyncio
from app.document_processor import extract_text_from_pdf
from app.chunking import chunk_document
from app.embeddings import generate_embeddings_batch
from app.vector_store import store_chunks, reset_collection, list_documents, sync_bm25_from_vector_store

async def index_all():
    docs = [
        ("nexuscorp_report", "sample_nexuscorp_report.pdf"),
        ("security_policy", "sample_security_policy.pdf"),
        ("product_spec", "sample_product_spec.pdf"),
    ]

    total_chunks = 0
    for doc_id, filename in docs:
        print(f"Processing {doc_id} from {filename}...")
        extracted = extract_text_from_pdf(filename)
        chunks = chunk_document(extracted, document_id=doc_id)
        texts = [c.content for c in chunks]
        embeddings = await generate_embeddings_batch(texts)
        stored = store_chunks(chunks, embeddings, document_id=doc_id)
        total_chunks += stored
        print(f"  Stored {stored} chunks for {doc_id}")

    print(f"\nSuccessfully indexed {total_chunks} total chunks across {len(docs)} documents.")
    docs_in_store = list_documents()
    print("Documents in vector store:")
    for d in docs_in_store:
        print(f"  ID: {d.document_id}, Name: {d.document_name}, Chunks: {d.chunk_count}, Pages: {d.total_pages}")

if __name__ == "__main__":
    asyncio.run(index_all())
