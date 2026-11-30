"""
Comparative benchmark: Custom RAG vs LangChain RAG on identical 32 queries.
"""
import asyncio
import time
from app.retrieval_evaluator import DEFAULT_BENCHMARK_CASES, _is_relevant
from app.rag import rag_query
from app.langchain_vector_store import langchain_similarity_search
from app.vector_store import SearchResult

def format_table(headers, rows):
    col_widths = [max(len(str(val)) for val in col) for col in zip(headers, *rows)]
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    sep_line = "-|-".join("-" * w for w in col_widths)
    row_lines = [" | ".join(str(val).ljust(w) for val, w in zip(row, col_widths)) for row in rows]
    return f"| {header_line} |\n| {sep_line} |\n" + "\n".join(f"| {r} |" for r in row_lines)

async def evaluate_pipeline(pipeline_name: str):
    cases = DEFAULT_BENCHMARK_CASES
    n = len(cases)

    p1_list = []
    p3_list = []
    p5_list = []
    r3_list = []
    r5_list = []
    rr_list = []
    latencies = []
    citation_correct_list = []

    for case in cases:
        t0 = time.perf_counter()

        # If LangChain pipeline: retrieve via LangChain similarity search
        # If Custom pipeline: retrieve via rag_search (Hybrid + Rerank)
        if pipeline_name == "langchain":
            from app.langchain_vector_store import langchain_similarity_search
            results = await langchain_similarity_search(query=case.query, top_k=5)
            from app.langchain_rag import langchain_rag_query
            resp = await langchain_rag_query(query=case.query, top_k=5)
        else:
            from app.rag import rag_search, rag_query
            results = await rag_search(query=case.query, top_k=5, retrieval_mode="hybrid", enable_reranking=True, rerank_method="cross_score")
            resp = await rag_query(query=case.query, top_k=5, pipeline="custom", retrieval_mode="hybrid", enable_reranking=True, rerank_method="cross_score")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        # Relevance checking using full chunk content and ground truth
        rel_flags = [_is_relevant(r, case) for r in results]

        p1 = 1.0 if (rel_flags and rel_flags[0]) else 0.0
        p3 = sum(rel_flags[:3]) / 3.0
        p5 = sum(rel_flags[:5]) / 5.0

        p1_list.append(p1)
        p3_list.append(p3)
        p5_list.append(p5)

        num_expected = max(1, len(case.expected_chunk_ids)) if case.expected_chunk_ids else (1 if case.expected_keywords else 0)
        if num_expected > 0:
            r3 = min(1.0, sum(rel_flags[:3]) / num_expected)
            r5 = min(1.0, sum(rel_flags[:5]) / num_expected)
            r3_list.append(r3)
            r5_list.append(r5)

        rr = 0.0
        for idx, is_rel in enumerate(rel_flags):
            if is_rel:
                rr = 1.0 / (idx + 1)
                break
        rr_list.append(rr)

        # Citation validation: does answer reference valid source or state unknown?
        if case.expected_keywords:
            has_valid_source = any(
                (case.expected_page in s.page_numbers if case.expected_page else True)
                for s in resp.sources
            )
            citation_correct_list.append(1.0 if has_valid_source else 0.0)
        else:
            is_unanswerable_handled = (
                len(resp.sources) == 0 or
                any(neg in resp.answer.lower() for neg in ["not mentioned", "not found", "does not contain", "no information", "cannot find"])
            )
            citation_correct_list.append(1.0 if is_unanswerable_handled else 0.0)

    ans_n = len(r3_list) if r3_list else 1
    return {
        "pipeline": pipeline_name,
        "p1": sum(p1_list) / n,
        "p3": sum(p3_list) / n,
        "p5": sum(p5_list) / n,
        "r3": sum(r3_list) / ans_n,
        "r5": sum(r5_list) / ans_n,
        "mrr": sum(rr_list) / n,
        "citation_acc": sum(citation_correct_list) / len(citation_correct_list),
        "avg_latency_ms": sum(latencies) / len(latencies),
    }

async def main():
    print("="*80)
    print("COMPARATIVE PIPELINE BENCHMARK: Custom RAG vs LangChain RAG")
    print(f"Dataset: 32 evaluation queries across 3 enterprise PDF documents")
    print("="*80)

    # 1. Evaluate Custom RAG
    print("Running Custom RAG pipeline...")
    res_custom = await evaluate_pipeline("custom")
    print(f"  Custom RAG: P@1={res_custom['p1']:.2%}, Recall@5={res_custom['r5']:.2%}, MRR={res_custom['mrr']:.4f}, Latency={res_custom['avg_latency_ms']:.1f}ms")

    # 2. Evaluate LangChain RAG
    print("Running LangChain RAG pipeline...")
    res_lc = await evaluate_pipeline("langchain")
    print(f"  LangChain RAG: P@1={res_lc['p1']:.2%}, Recall@5={res_lc['r5']:.2%}, MRR={res_lc['mrr']:.4f}, Latency={res_lc['avg_latency_ms']:.1f}ms")

    headers = [
        "Pipeline",
        "Precision@1",
        "Precision@3",
        "Recall@5",
        "MRR",
        "Citation Accuracy",
        "Avg Latency (ms)",
    ]
    rows = [
        [
            "Custom RAG (Hybrid + Rerank)",
            f"{res_custom['p1']:.2%}",
            f"{res_custom['p3']:.2%}",
            f"{res_custom['r5']:.2%}",
            f"{res_custom['mrr']:.4f}",
            f"{res_custom['citation_acc']:.2%}",
            f"{res_custom['avg_latency_ms']:.1f} ms",
        ],
        [
            "LangChain RAG (LCEL Dense)",
            f"{res_lc['p1']:.2%}",
            f"{res_lc['p3']:.2%}",
            f"{res_lc['r5']:.2%}",
            f"{res_lc['mrr']:.4f}",
            f"{res_lc['citation_acc']:.2%}",
            f"{res_lc['avg_latency_ms']:.1f} ms",
        ],
    ]
    print("\n" + "="*80)
    print("FINAL PIPELINE COMPARISON TABLE")
    print("="*80)
    print(format_table(headers, rows))

if __name__ == "__main__":
    asyncio.run(main())
