"""Verify ChromaDB disk persistence, restart re-hydration, and deletion sync."""
import asyncio
from app import vector_store
from app.bm25_retriever import get_bm25_index
from app.rag import rag_search
from app.document_processor import extract_text_from_pdf
from app.chunking import chunk_document
from app.embeddings import generate_embeddings_batch

async def test_persistence_and_sync():
    print("="*70)
    print("VERIFYING PERSISTENCE AND SYNCHRONIZATION")
    print("="*70)

    # Step 1: Simulate Process Shutdown / Restart
    print("1. Simulating fresh restart (resetting memory pointers)...")
    vector_store._client = None
    vector_store._collection = None
    get_bm25_index().clear()

    print(f"   In-memory BM25 docs count immediately after reset: {get_bm25_index().total_docs}")

    # Step 2: Access store (triggers auto-sync on restart)
    collection = vector_store._get_collection()
    print(f"   ChromaDB persistent collection count: {collection.count()} chunks retained on disk.")
    print(f"   In-memory BM25 index count after auto-hydration: {get_bm25_index().total_docs} chunks.")
    assert collection.count() == 9, f"Expected 9 chunks in ChromaDB, found {collection.count()}"
    assert get_bm25_index().total_docs == 9, f"Expected 9 chunks in BM25, found {get_bm25_index().total_docs}"

    # Step 3: Verify Hybrid search works immediately after restart
    print("\n2. Executing hybrid search immediately after restart...")
    res = await rag_search("Project Orion", top_k=3, retrieval_mode="hybrid")
    print(f"   Hybrid search returned {len(res)} chunks:")
    for r in res:
        print(f"     - Chunk: {r.chunk_id} | RRF distance: {r.distance}")
    assert len(res) > 0, "Hybrid search failed to return results after restart"

    # Step 4: Verify Deletion synchronization across ChromaDB and BM25
    print("\n3. Testing document deletion synchronization...")
    del_id = "product_spec"
    deleted_count = vector_store.delete_document(del_id)
    print(f"   Deleted document '{del_id}': {deleted_count} chunks removed.")

    new_chroma_count = vector_store._get_collection().count()
    new_bm25_count = get_bm25_index().total_docs
    print(f"   ChromaDB count after deletion: {new_chroma_count}")
    print(f"   BM25 count after deletion: {new_bm25_count}")
    assert new_chroma_count == 7, f"Expected 7 chunks in ChromaDB, found {new_chroma_count}"
    assert new_bm25_count == 7, f"Expected 7 chunks in BM25, found {new_bm25_count}"

    # Verify deleted document chunks cannot be retrieved in ChromaDB or BM25
    chroma_check = vector_store.search_similar([0.1]*768, top_k=5, document_id=del_id)
    bm25_check = get_bm25_index().search("Orion", top_k=5, document_id=del_id)
    print(f"   ChromaDB search for deleted doc: {len(chroma_check)} results (expected 0)")
    print(f"   BM25 search for deleted doc: {len(bm25_check)} results (expected 0)")
    assert len(chroma_check) == 0
    assert len(bm25_check) == 0

    # Step 5: Restore product_spec so corpus remains intact
    print("\n4. Restoring 'product_spec' into store...")
    extracted = extract_text_from_pdf("sample_product_spec.pdf")
    chunks = chunk_document(extracted, document_id=del_id)
    texts = [c.content for c in chunks]
    embeddings = await generate_embeddings_batch(texts)
    vector_store.store_chunks(chunks, embeddings, document_id=del_id)

    restored_chroma = vector_store._get_collection().count()
    restored_bm25 = get_bm25_index().total_docs
    print(f"   Restored ChromaDB count: {restored_chroma}")
    print(f"   Restored BM25 count: {restored_bm25}")
    assert restored_chroma == 9
    assert restored_bm25 == 9
    print("\nPersistence and synchronization verification PASSED successfully!")

if __name__ == "__main__":
    asyncio.run(test_persistence_and_sync())
