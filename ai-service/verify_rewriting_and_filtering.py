"""Verify Query Rewriting edge cases and Metadata Filtering capabilities."""
import asyncio
import time
from app.query_rewriter import rewrite_query, _needs_rewriting
from app.schemas import Message, Role
from app.rag import rag_search

async def verify_query_rewriting():
    print("="*70)
    print("1. QUERY REWRITING VERIFICATION")
    print("="*70)

    sample_history = [
        Message(role=Role.user, content="Tell me about Project Orion."),
        Message(role=Role.assistant, content="Project Orion is NexusCorp's enterprise agentic AI platform launched in Q3. The primary engineering data center is in Zurich, Switzerland."),
    ]

    cases = [
        ("Clear standalone with history", "Who is the Chief Executive Officer of NexusCorp?", sample_history, False),
        ("Pronoun 'it' with history", "Where is it located?", sample_history, True),
        ("Pronoun 'they' with history", "What LLMs do they use?", sample_history, True),
        ("Pronoun 'that' with history", "What powers that facility?", sample_history, True),
        ("Follow-up with entity reference", "What is its secondary disaster recovery site?", sample_history, True),
        ("Empty conversation history", "Where is it located?", [], False),
        ("Ambiguous reference", "Who is leading that project?", sample_history, True),
        ("Question that should NOT be rewritten", "What is document SEC-POL-2024-V3?", sample_history, False),
    ]

    for label, query, history, expect_trigger in cases:
        t0 = time.perf_counter()
        heuristic_triggered = _needs_rewriting(query, history)
        rewritten, was_rewritten = await rewrite_query(query, conversation_history=history)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        status = "TRIGGERED" if was_rewritten else "SKIPPED"
        print(f"[{label}]")
        print(f"  Input query: '{query}'")
        print(f"  Heuristic trigger: {heuristic_triggered} (Expected trigger: {expect_trigger})")
        print(f"  Status: {status} in {elapsed_ms:.1f}ms")
        print(f"  Rewritten query: '{rewritten}'\n")

    # Verify retrieval impact: original vs rewritten
    ambiguous_q = "Where is it located?"
    rewritten_q, _ = await rewrite_query(ambiguous_q, sample_history)
    print("--- Retrieval Impact Comparison ---")
    orig_res = await rag_search(ambiguous_q, top_k=2, retrieval_mode="hybrid")
    print(f"Query: '{ambiguous_q}'")
    for r in orig_res:
        print(f"  Chunk: {r.chunk_id} | Preview: {r.content[:80]}...")

    rewr_res = await rag_search(rewritten_q, top_k=2, retrieval_mode="hybrid")
    print(f"\nQuery: '{rewritten_q}'")
    for r in rewr_res:
        print(f"  Chunk: {r.chunk_id} | Preview: {r.content[:80]}...")

async def verify_metadata_filtering():
    print("\n" + "="*70)
    print("2. METADATA FILTERING VERIFICATION")
    print("="*70)

    # 1. Semantic search + document_id filter
    q = "What is the encryption standard?"
    res_dense_sec = await rag_search(q, top_k=3, retrieval_mode="dense", document_id="security_policy")
    res_dense_rep = await rag_search(q, top_k=3, retrieval_mode="dense", document_id="nexuscorp_report")
    print(f"[Dense + document_id filter]")
    print(f"  Filtered to 'security_policy': {len(res_dense_sec)} chunks -> {[r.chunk_id for r in res_dense_sec]}")
    print(f"  Filtered to 'nexuscorp_report': {len(res_dense_rep)} chunks -> {[r.chunk_id for r in res_dense_rep]}")

    # 2. BM25 + document_name filter
    q_bm25 = "Zurich data center"
    res_bm25_sec = await rag_search(q_bm25, top_k=3, retrieval_mode="sparse", document_name="sample_security_policy.pdf")
    res_bm25_rep = await rag_search(q_bm25, top_k=3, retrieval_mode="sparse", document_name="sample_nexuscorp_report.pdf")
    print(f"\n[BM25 + document_name filter]")
    print(f"  Filtered to 'sample_security_policy.pdf': {len(res_bm25_sec)} chunks -> {[r.chunk_id for r in res_bm25_sec]}")
    print(f"  Filtered to 'sample_nexuscorp_report.pdf': {len(res_bm25_rep)} chunks -> {[r.chunk_id for r in res_bm25_rep]}")

    # 3. Hybrid search + document_id filter
    res_hyb = await rag_search("Project Orion", top_k=3, retrieval_mode="hybrid", document_id="product_spec")
    print(f"\n[Hybrid + document_id filter]")
    print(f"  Filtered to 'product_spec': {len(res_hyb)} chunks -> {[r.chunk_id for r in res_hyb]}")

    # 4. Filtering on non-existent document
    res_nonexistent = await rag_search("revenue", top_k=3, retrieval_mode="hybrid", document_id="non_existent_doc_id")
    print(f"\n[Filtering on non-existent document]")
    print(f"  Expected 0 results: Got {len(res_nonexistent)} chunks")

    # 5. Page-specific filtering (Page 1 vs Page 2 of security_policy)
    res_p1 = await rag_search("SLA or policy", top_k=3, retrieval_mode="hybrid", document_id="security_policy", page_number=1)
    res_p2 = await rag_search("SLA or policy", top_k=3, retrieval_mode="hybrid", document_id="security_policy", page_number=2)
    print(f"\n[Page-specific filtering across multiple pages]")
    print(f"  security_policy Page 1: {[r.chunk_id for r in res_p1]}")
    print(f"  security_policy Page 2: {[r.chunk_id for r in res_p2]}")

if __name__ == "__main__":
    asyncio.run(verify_query_rewriting())
    asyncio.run(verify_metadata_filtering())
