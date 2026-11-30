"""
Complete End-to-End Verification Script for Nexus AI - Phase 1, Phase 2, and Phase 3.
Tests live HTTP endpoints against real Ollama, nomic-embed-text, and llama3.2:3b.
"""
import httpx
import json
import time

BASE_URL = "http://127.0.0.1:8000"

def run_e2e_verification():
    print("=" * 60)
    print("NEXUS AI - PHASE 3 ADVANCED RAG END-TO-END VERIFICATION")
    print("=" * 60)
    
    with httpx.Client(base_url=BASE_URL, timeout=120.0) as client:
        # 0. Clean any preexisting documents
        existing = client.get("/documents").json().get("documents", [])
        for doc in existing:
            client.post(f"/documents/{doc['document_id']}/delete")

        # 1. Health check
        print("\n[Step 1] Checking /health endpoint...")
        r = client.get("/health")
        assert r.status_code == 200, f"Health check failed: {r.text}"
        health = r.json()
        print(f"Status: {health['status']}")
        print(f"Ollama connected: {health['ollama_connected']}")
        print(f"LLM model ({health['model']}) available: {health['model_available']}")
        print(f"Embedding model ({health['embedding_model']}) available: {health['embedding_model_available']}")
        assert health["status"] == "healthy"
        assert health["model_available"] is True
        assert health["embedding_model_available"] is True

        # 2. Upload sample PDF
        print("\n[Step 2] Uploading sample_nexuscorp_report.pdf via POST /documents/upload...")
        with open("sample_nexuscorp_report.pdf", "rb") as f:
            files = {"file": ("sample_nexuscorp_report.pdf", f, "application/pdf")}
            r = client.post("/documents/upload", files=files)
        assert r.status_code == 200, f"Upload failed: {r.text}"
        upload_resp = r.json()
        doc_id = upload_resp["document_id"]
        print(f"Uploaded successfully!")
        print(f"  Document ID: {doc_id}")
        print(f"  Filename: {upload_resp['filename']}")
        print(f"  Total pages: {upload_resp['total_pages']}")
        print(f"  Total chunks created & stored: {upload_resp['total_chunks']}")
        assert upload_resp["total_pages"] == 2
        assert upload_resp["total_chunks"] >= 2

        # 3. List documents
        print("\n[Step 3] Listing documents via GET /documents...")
        r = client.get("/documents")
        assert r.status_code == 200
        docs = r.json()
        print(f"Total documents in database: {docs['total_count']}")
        for d in docs["documents"]:
            print(f"  - {d['document_name']} (ID: {d['document_id']}, Pages: {d['total_pages']}, Chunks: {d['chunk_count']})")
        assert any(d["document_id"] == doc_id for d in docs["documents"])

        # 4. Duplicate upload check
        print("\n[Step 4] Testing duplicate upload rejection...")
        with open("sample_nexuscorp_report.pdf", "rb") as f:
            files = {"file": ("sample_nexuscorp_report.pdf", f, "application/pdf")}
            r = client.post("/documents/upload", files=files)
        print(f"Duplicate upload status: {r.status_code} (Expected: 409)")
        assert r.status_code == 409

        # 5. Hybrid Semantic & BM25 Search with RRF via POST /rag/search
        print("\n[Step 5] Testing Hybrid search (Dense + BM25 with RRF) via POST /rag/search...")
        query_search = "Where is the primary engineering data center located?"
        r = client.post("/rag/search", json={
            "query": query_search,
            "top_k": 2,
            "retrieval_mode": "hybrid",
            "enable_reranking": True,
        })
        assert r.status_code == 200
        search_res = r.json()
        print(f"Query: '{query_search}'")
        print(f"Retrieval mode: {search_res['retrieval_mode']} | Rerank applied: {search_res['rerank_applied']}")
        print(f"Found {search_res['total_results']} chunks:")
        for res in search_res["results"]:
            print(f"  [Chunk {res['chunk_id']}] Pages: {res['page_numbers']} | Distance: {res['distance']:.4f}")
            print(f"  Text preview: {res['content'][:120]}...")
        assert len(search_res["results"]) > 0
        assert any("Zurich" in res["content"] for res in search_res["results"])

        # 6. Metadata Filtering by Page Number
        print("\n[Step 6] Testing metadata filtering by page_number = 2...")
        r = client.post("/rag/search", json={
            "query": "revenue",
            "top_k": 2,
            "retrieval_mode": "hybrid",
            "page_number": 2,
        })
        assert r.status_code == 200
        page2_res = r.json()["results"]
        for res in page2_res:
            print(f"  [Chunk {res['chunk_id']}] Pages: {res['page_numbers']}")
            assert 2 in res["page_numbers"]

        # 7. Conversational Query Rewriting
        print("\n[Step 7] Testing Conversational Query Rewriting via POST /rag/query...")
        followup_q = "Where is its engineering center?"
        conv_history = [
            {"role": "user", "content": "What is Project Orion?"},
            {"role": "assistant", "content": "Project Orion is NexusCorp's enterprise agentic platform launched in Q3."},
        ]
        start_t = time.time()
        r = client.post("/rag/query", json={
            "query": followup_q,
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "enable_query_rewriting": True,
            "enable_reranking": True,
            "conversation_history": conv_history,
        })
        assert r.status_code == 200
        ans_rewrite = r.json()
        elapsed = time.time() - start_t
        print(f"Original Query: '{followup_q}'")
        print(f"Was Rewritten: {ans_rewrite['was_rewritten']}")
        print(f"Rewritten Query: '{ans_rewrite['rewritten_query']}'")
        print(f"LLM Answer ({elapsed:.1f}s):\n{ans_rewrite['answer']}")
        assert ans_rewrite["was_rewritten"] is True
        assert "orion" in ans_rewrite["rewritten_query"].lower()
        assert "zurich" in ans_rewrite["answer"].lower()

        # 8. RAG Query with Hybrid + Reranking (Page 1 facts)
        print("\n[Step 8] Asking question with Hybrid Retrieval & Reranking...")
        q1 = "Who is the CEO of NexusCorp and what was the FY2024 revenue?"
        r = client.post("/rag/query", json={
            "query": q1,
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "enable_reranking": True,
        })
        assert r.status_code == 200
        ans1 = r.json()
        print(f"LLM Answer:\n{ans1['answer']}")
        print(f"Sources cited:")
        for s in ans1["sources"]:
            print(f"  - {s['document_name']}, Pages: {s['page_numbers']}, Relevance: {s['relevance_score']}")
        answer_lower = ans1["answer"].lower()
        assert "elena" in answer_lower or "rostova" in answer_lower
        assert "450" in answer_lower
        assert any(1 in s["page_numbers"] for s in ans1["sources"])

        # 9. Honest negative response test
        print("\n[Step 9] Asking question NOT in the document...")
        q3 = "What was the company's revenue in the year 1850?"
        r = client.post("/rag/query", json={"query": q3, "top_k": 3, "retrieval_mode": "hybrid"})
        assert r.status_code == 200
        ans3 = r.json()
        print(f"LLM Answer:\n{ans3['answer']}")
        ans3_lower = ans3["answer"].lower()
        assert any(phrase in ans3_lower for phrase in ["not found", "not provided", "not available", "does not contain", "no mention", "could not find", "not in the context", "not mentioned", "does not mention"])

        # 10. Live Evaluation Benchmark Endpoint
        print("\n[Step 10] Testing POST /rag/evaluate endpoint...")
        r = client.post("/rag/evaluate?top_k=3")
        assert r.status_code == 200
        eval_resp = r.json()
        print(f"Benchmark executed across {eval_resp['total_queries']} queries (Top-K={eval_resp['k']}):")
        for strat in eval_resp["strategies"]:
            print(f"  - {strat['strategy']}: Precision@K={strat['precision_at_k']:.2%}, Recall@K={strat['recall_at_k']:.2%}, MRR={strat['mrr']:.4f}, Latency={strat['avg_latency_ms']:.1f}ms")

        # 11. Delete document
        print("\n[Step 11] Deleting document via POST /documents/{id}/delete...")
        r = client.post(f"/documents/{doc_id}/delete")
        assert r.status_code == 200
        del_resp = r.json()
        print(f"Deleted: {del_resp['message']}")
        assert del_resp["chunks_deleted"] >= 2

        # Verify deletion
        r = client.get("/documents")
        assert r.json()["total_count"] == 0
        print("Confirmed: Document list is now empty.")

    print("\n" + "=" * 60)
    print("ALL 11 ADVANCED RAG END-TO-END STEPS PASSED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    run_e2e_verification()
