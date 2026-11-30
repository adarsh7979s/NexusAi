"""Execute empirical evaluation of all retrieval strategies on the 32-query corpus."""
import asyncio
import time
from app.retrieval_evaluator import DEFAULT_BENCHMARK_CASES, _is_relevant
from app.rag import rag_search

def format_table(headers, rows):
    col_widths = [max(len(str(val)) for val in col) for col in zip(headers, *rows)]
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    sep_line = "-|-".join("-" * w for w in col_widths)
    row_lines = [" | ".join(str(val).ljust(w) for val, w in zip(row, col_widths)) for row in rows]
    return f"| {header_line} |\n| {sep_line} |\n" + "\n".join(f"| {r} |" for r in row_lines)

async def evaluate_strategy_detailed(strategy_name: str, retrieval_mode: str, enable_reranking: bool, rerank_method: str = "cross_score"):
    cases = DEFAULT_BENCHMARK_CASES
    n = len(cases)

    p1_list = []
    p3_list = []
    p5_list = []
    r3_list = []
    r5_list = []
    rr_list = []
    latencies = []

    # Category breakdowns: category -> list of (p1, p3, p5, r3, r5, rr)
    cat_metrics = {}

    for case in cases:
        t0 = time.perf_counter()
        results = await rag_search(
            query=case.query,
            top_k=5,
            retrieval_mode=retrieval_mode,
            enable_reranking=enable_reranking,
            rerank_method=rerank_method,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)

        relevance_flags = [_is_relevant(r, case) for r in results]

        # P@1, P@3, P@5
        p1 = 1.0 if (len(relevance_flags) >= 1 and relevance_flags[0]) else 0.0
        p3 = sum(relevance_flags[:3]) / 3.0
        p5 = sum(relevance_flags[:5]) / 5.0

        p1_list.append(p1)
        p3_list.append(p3)
        p5_list.append(p5)

        # Recall
        num_expected = len(case.expected_chunk_ids)
        if num_expected > 0:
            r3 = min(1.0, sum(relevance_flags[:3]) / num_expected)
            r5 = min(1.0, sum(relevance_flags[:5]) / num_expected)
        else:
            # For unanswerable queries, if 0 relevant items exist, no false recall
            r3 = None
            r5 = None

        if r3 is not None:
            r3_list.append(r3)
            r5_list.append(r5)

        # MRR
        rr = 0.0
        for rank_zero, is_rel in enumerate(relevance_flags):
            if is_rel:
                rr = 1.0 / (rank_zero + 1)
                break
        rr_list.append(rr)

        # Record by category
        cat = case.category
        if cat not in cat_metrics:
            cat_metrics[cat] = {"p1": [], "p3": [], "p5": [], "r3": [], "r5": [], "rr": []}
        cat_metrics[cat]["p1"].append(p1)
        cat_metrics[cat]["p3"].append(p3)
        cat_metrics[cat]["p5"].append(p5)
        if r3 is not None:
            cat_metrics[cat]["r3"].append(r3)
            cat_metrics[cat]["r5"].append(r5)
        cat_metrics[cat]["rr"].append(rr)

    return {
        "strategy": strategy_name,
        "p1": sum(p1_list) / n,
        "p3": sum(p3_list) / n,
        "p5": sum(p5_list) / n,
        "r3": sum(r3_list) / len(r3_list) if r3_list else 0.0,
        "r5": sum(r5_list) / len(r5_list) if r5_list else 0.0,
        "mrr": sum(rr_list) / n,
        "latency_ms": sum(latencies) / len(latencies),
        "by_category": {
            cat: {
                "p1": sum(m["p1"]) / len(m["p1"]),
                "p3": sum(m["p3"]) / len(m["p3"]),
                "r3": sum(m["r3"]) / len(m["r3"]) if m["r3"] else 0.0,
                "mrr": sum(m["rr"]) / len(m["rr"]),
            }
            for cat, m in cat_metrics.items()
        }
    }

async def main():
    print("Synchronizing BM25 index from ChromaDB...")
    from app.vector_store import sync_bm25_from_vector_store
    count = sync_bm25_from_vector_store()
    print(f"BM25 synchronized with {count} chunks.")

    print("Running Full Comparative Retrieval Evaluation (32 queries across 3 documents)...")
    strategies = [
        ("Dense Retrieval", "dense", False, "cross_score"),
        ("Sparse Retrieval (BM25)", "sparse", False, "cross_score"),
        ("Hybrid Retrieval (RRF)", "hybrid", False, "cross_score"),
        ("Hybrid + Reranking (Lexical)", "hybrid", True, "cross_score"),
        ("Hybrid + Reranking (LLM)", "hybrid", True, "llm"),
    ]

    all_results = []
    for name, mode, rerank, method in strategies:
        print(f"Evaluating: {name}...")
        res = await evaluate_strategy_detailed(name, mode, rerank, method)
        all_results.append(res)
        print(f"  P@1={res['p1']:.2%}, P@3={res['p3']:.2%}, P@5={res['p5']:.2%}, R@3={res['r3']:.2%}, R@5={res['r5']:.2%}, MRR={res['mrr']:.4f}, Latency={res['latency_ms']:.1f}ms")

    print("\n" + "="*80)
    print("FINAL RETRIEVAL BENCHMARK TABLE")
    print("="*80)
    headers = ["Strategy", "P@1", "P@3", "P@5", "R@3", "R@5", "MRR", "Latency (ms)"]
    rows = [
        [
            r["strategy"],
            f"{r['p1']:.2%}",
            f"{r['p3']:.2%}",
            f"{r['p5']:.2%}",
            f"{r['r3']:.2%}",
            f"{r['r5']:.2%}",
            f"{r['mrr']:.4f}",
            f"{r['latency_ms']:.1f} ms",
        ]
        for r in all_results
    ]
    print(format_table(headers, rows))

    print("\n" + "="*80)
    print("PER-CATEGORY BREAKDOWN (MRR)")
    print("="*80)
    categories = list(all_results[0]["by_category"].keys())
    cat_headers = ["Strategy"] + categories
    cat_rows = []
    for r in all_results:
        row = [r["strategy"]]
        for cat in categories:
            row.append(f"{r['by_category'][cat]['mrr']:.3f}")
        cat_rows.append(row)
    print(format_table(cat_headers, cat_rows))

if __name__ == "__main__":
    asyncio.run(main())
