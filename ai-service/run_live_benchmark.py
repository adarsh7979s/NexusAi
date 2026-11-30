"""
Script to execute the live empirical retrieval benchmark on actual document chunks.
Calculates Precision@K, Recall@K, and MRR across:
1. Dense Retrieval
2. Sparse Retrieval (BM25)
3. Hybrid Retrieval (RRF)
4. Hybrid Retrieval + Reranking
"""
import asyncio
from app.document_processor import extract_text_from_pdf
from app.chunking import chunk_document
from app.embeddings import generate_embeddings_batch
from app.vector_store import store_chunks, delete_document, sync_bm25_from_vector_store
from app.retrieval_evaluator import run_retrieval_benchmark, DEFAULT_BENCHMARK_CASES

async def main():
    print("=" * 60)
    print("NEXUS AI - PHASE 3 RETRIEVAL BENCHMARK EXECUTION")
    print("=" * 60)

    # 1. Ingest sample document to ensure live corpus is present
    doc_path = "sample_nexuscorp_report.pdf"
    doc_text = extract_text_from_pdf(doc_path)
    chunks = chunk_document(doc_text, chunk_size=1000, chunk_overlap=200, document_id="benchmark_doc")
    
    # Generate embeddings and store
    texts = [c.content for c in chunks]
    embeddings = await generate_embeddings_batch(texts)
    store_chunks(chunks, embeddings, document_id="benchmark_doc")
    print(f"Indexed {len(chunks)} chunks into ChromaDB and BM25 index.")

    # 2. Run benchmark
    print("\nRunning benchmark across 4 retrieval strategies (Top-K = 3)...")
    metrics, report_md = await run_retrieval_benchmark(top_k=3)
    
    print("\n" + report_md)
    print("\n" + "=" * 60)
    print("Benchmark complete!")
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(main())
