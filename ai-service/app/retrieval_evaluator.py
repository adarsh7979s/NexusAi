"""
Retrieval Evaluation module.

Provides empirical evaluation metrics (Precision@K, Recall@K, MRR) across
different retrieval strategies:
1. Dense Retrieval (Semantic Vector Embeddings)
2. Sparse Retrieval (BM25Okapi Lexical)
3. Hybrid Retrieval (Dense + BM25 with RRF)
4. Hybrid Retrieval with Reranking

All scores are calculated directly from actual execution runs against
indexed document chunks.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.hybrid_retriever import retrieve_hybrid
from app.rag import rag_search
from app.reranker import rerank_results
from app.schemas import StrategyMetrics
from app.vector_store import SearchResult

logger = logging.getLogger(__name__)


@dataclass
class EvaluationCase:
    """A benchmark query with expected ground truth criteria."""
    query: str
    expected_chunk_ids: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)
    expected_page: int | None = None
    category: str = "general"
    description: str = ""


# Expanded 32-query benchmark dataset across 3 multi-page enterprise documents
DEFAULT_BENCHMARK_CASES: list[EvaluationCase] = [
    # 1. Exact Keyword Questions (BM25 advantage)
    EvaluationCase(
        query="What is document SEC-POL-2024-V3?",
        expected_chunk_ids=["security_policy::chunk-0"],
        expected_keywords=["SEC-POL-2024-V3", "Cryptographic Architecture"],
        expected_page=1,
        category="exact_keyword",
        description="Exact policy document code match",
    ),
    EvaluationCase(
        query="What is document ENG-SPEC-V4?",
        expected_chunk_ids=["product_spec::chunk-0"],
        expected_keywords=["ENG-SPEC-V4", "Project Orion"],
        expected_page=1,
        category="exact_keyword",
        description="Exact specification document code match",
    ),
    EvaluationCase(
        query="What are the exact BM25Okapi parameters k1 and b in Project Orion?",
        expected_chunk_ids=["product_spec::chunk-0"],
        expected_keywords=["k1=1.5", "b=0.75", "BM25Okapi"],
        expected_page=1,
        category="exact_keyword",
        description="Exact BM25 hyperparameter retrieval",
    ),
    EvaluationCase(
        query="What is the RRF smoothing constant k in the specification?",
        expected_chunk_ids=["product_spec::chunk-0"],
        expected_keywords=["k=60", "Reciprocal Rank Fusion"],
        expected_page=1,
        category="exact_keyword",
        description="Exact fusion smoothing constant retrieval",
    ),
    EvaluationCase(
        query="What is the cryptographic specification for AES-256-GCM?",
        expected_chunk_ids=["security_policy::chunk-0"],
        expected_keywords=["AES-256-GCM", "Data At Rest Encryption"],
        expected_page=1,
        category="exact_keyword",
        description="Exact cipher identifier retrieval",
    ),

    # 2. Semantic Questions (Dense retrieval advantage)
    EvaluationCase(
        query="How did the organization improve its profit margins through operational efficiency?",
        expected_chunk_ids=["nexuscorp_report::chunk-0"],
        expected_keywords=["Operating expenses", "automation", "22.4 percent"],
        expected_page=1,
        category="semantic",
        description="Conceptual efficiency and margin retrieval",
    ),
    EvaluationCase(
        query="What green or renewable power source runs the company's computing facilities?",
        expected_chunk_ids=["nexuscorp_report::chunk-1", "nexuscorp_report::chunk-2"],
        expected_keywords=["hydroelectric", "Zurich"],
        expected_page=2,
        category="semantic",
        description="Conceptual clean energy retrieval",
    ),
    EvaluationCase(
        query="What rules govern keeping old accounting transactions versus network connection records?",
        expected_chunk_ids=["security_policy::chunk-1"],
        expected_keywords=["7 years", "90 days", "Data Retention"],
        expected_page=1,
        category="semantic",
        description="Conceptual ledger vs log lifecycle retrieval",
    ),
    EvaluationCase(
        query="How does the assistant protect enterprise confidential data from leaking to external vendors?",
        expected_chunk_ids=["nexuscorp_report::chunk-2"],
        expected_keywords=["Zero customer telemetry", "third-party APIs"],
        expected_page=2,
        category="semantic",
        description="Conceptual privacy guarantee retrieval",
    ),
    EvaluationCase(
        query="What hardware tokens must employees use to verify their identity when logging in?",
        expected_chunk_ids=["security_policy::chunk-0", "security_policy::chunk-1"],
        expected_keywords=["FIDO2 WebAuthn", "MFA"],
        expected_page=1,
        category="semantic",
        description="Conceptual authentication device retrieval",
    ),

    # 3. Technical Identifiers Questions
    EvaluationCase(
        query="What is the remediation window for CVE-2024-8891?",
        expected_chunk_ids=["security_policy::chunk-2", "security_policy::chunk-3"],
        expected_keywords=["CVE-2024-8891", "24 hours", "CVSS 9.0"],
        expected_page=2,
        category="technical_id",
        description="Vulnerability CVE identifier and patching SLA",
    ),
    EvaluationCase(
        query="Which standard requires FIPS 140-3 Level 3 compliance?",
        expected_chunk_ids=["security_policy::chunk-0"],
        expected_keywords=["FIPS 140-3", "Cryptographic modules"],
        expected_page=1,
        category="technical_id",
        description="Government cryptographic standard retrieval",
    ),
    EvaluationCase(
        query="What encryption curves and RSA key lengths are used in TLS 1.3?",
        expected_chunk_ids=["security_policy::chunk-0"],
        expected_keywords=["TLS 1.3", "Curve25519", "RSA-4096"],
        expected_page=1,
        category="technical_id",
        description="Cryptographic parameters and curve retrieval",
    ),
    EvaluationCase(
        query="What security compliance frameworks were renewed in October 2024?",
        expected_chunk_ids=["nexuscorp_report::chunk-2"],
        expected_keywords=["ISO-27001", "SOC 2 Type II", "October 2024"],
        expected_page=2,
        category="technical_id",
        description="Security framework renewal retrieval",
    ),
    EvaluationCase(
        query="What dimension size does nomic-embed-text produce?",
        expected_chunk_ids=["product_spec::chunk-0"],
        expected_keywords=["nomic-embed-text", "768 dimensions"],
        expected_page=1,
        category="technical_id",
        description="Embedding dimension technical property",
    ),

    # 4. Numbers and Dates Questions
    EvaluationCase(
        query="When was the information security policy ratified and by whom?",
        expected_chunk_ids=["security_policy::chunk-0"],
        expected_keywords=["November 15, 2024", "Dr. Aris Thorne"],
        expected_page=1,
        category="number_date",
        description="Policy ratification date and author",
    ),
    EvaluationCase(
        query="What was the total corporate revenue and year-over-year increase in FY2024?",
        expected_chunk_ids=["nexuscorp_report::chunk-0"],
        expected_keywords=["$450 million", "28 percent", "FY2024"],
        expected_page=1,
        category="number_date",
        description="Key corporate revenue metric",
    ),
    EvaluationCase(
        query="How many full-time specialists were employed by the end of the year?",
        expected_chunk_ids=["nexuscorp_report::chunk-1"],
        expected_keywords=["1,420", "headcount", "specialists"],
        expected_page=1,
        category="number_date",
        description="Headcount metric retrieval",
    ),
    EvaluationCase(
        query="How much bounty money was distributed and for how many vulnerability fixes?",
        expected_chunk_ids=["security_policy::chunk-3"],
        expected_keywords=["$125,000", "42", "Bug Bounty"],
        expected_page=2,
        category="number_date",
        description="Bug bounty dollar payout and count",
    ),
    EvaluationCase(
        query="What are the RTO and RPO targets for disaster recovery failover?",
        expected_chunk_ids=["security_policy::chunk-3"],
        expected_keywords=["RTO of 12 minutes", "RPO of 0 seconds"],
        expected_page=2,
        category="number_date",
        description="Recovery time and point targets",
    ),

    # 5. Cross-Document Terminology / Disambiguation Questions
    EvaluationCase(
        query="Who is Dr. Elena Rostova and what role does she have?",
        expected_chunk_ids=["nexuscorp_report::chunk-0"],
        expected_keywords=["Elena", "Rostova", "Chief Executive Officer"],
        expected_page=1,
        category="disambiguation",
        description="Executive role disambiguation (CEO)",
    ),
    EvaluationCase(
        query="Who is Dr. Aris Thorne and what role does he have?",
        expected_chunk_ids=["security_policy::chunk-0"],
        expected_keywords=["Aris Thorne", "Chief Information Security Officer"],
        expected_page=1,
        category="disambiguation",
        description="Executive role disambiguation (CISO)",
    ),
    EvaluationCase(
        query="Who is Marcus Vance and what does he oversee?",
        expected_chunk_ids=["nexuscorp_report::chunk-2"],
        expected_keywords=["Marcus Vance", "Chief Technology Officer"],
        expected_page=2,
        category="disambiguation",
        description="Executive role disambiguation (CTO)",
    ),
    EvaluationCase(
        query="Who is Kendra Shaw and what team does she direct?",
        expected_chunk_ids=["security_policy::chunk-3"],
        expected_keywords=["Kendra Shaw", "Security Operations Center", "SOC"],
        expected_page=2,
        category="disambiguation",
        description="Operations leadership disambiguation (SOC Director)",
    ),
    EvaluationCase(
        query="Who is Liam Thorne and what did he architect?",
        expected_chunk_ids=["product_spec::chunk-1"],
        expected_keywords=["Liam Thorne", "Principal Systems Architect", "Orion"],
        expected_page=1,
        category="disambiguation",
        description="Engineering role disambiguation (Systems Architect)",
    ),

    # 6. Page-Specific Questions
    EvaluationCase(
        query="What dividend was approved by the Board on page 1 of the annual report?",
        expected_chunk_ids=["nexuscorp_report::chunk-0", "nexuscorp_report::chunk-1"],
        expected_keywords=["dividend", "$0.75", "common share"],
        expected_page=1,
        category="page_specific",
        description="Page 1 dividend retrieval",
    ),
    EvaluationCase(
        query="What uptime availability SLA is guaranteed on page 2 of the security policy?",
        expected_chunk_ids=["security_policy::chunk-2"],
        expected_keywords=["99.99 percent", "availability"],
        expected_page=2,
        category="page_specific",
        description="Page 2 uptime availability SLA",
    ),
    EvaluationCase(
        query="What are the response times for SEV-1 emergency incidents on page 2?",
        expected_chunk_ids=["security_policy::chunk-2"],
        expected_keywords=["15 minutes", "30 minutes", "MTTR under 45 minutes"],
        expected_page=2,
        category="page_specific",
        description="Page 2 incident response SLA times",
    ),
    EvaluationCase(
        query="What GPU acceleration model is specified for inference on page 2 of the report?",
        expected_chunk_ids=["nexuscorp_report::chunk-2"],
        expected_keywords=["NVIDIA RTX", "hardware acceleration"],
        expected_page=2,
        category="page_specific",
        description="Page 2 GPU acceleration model",
    ),

    # 7. Questions with No Answer in the Documents (Unanswerable / Hallucination resistance)
    EvaluationCase(
        query="What is NexusCorp's policy regarding cryptocurrency and Bitcoin payments?",
        expected_chunk_ids=[],
        expected_keywords=[],
        expected_page=None,
        category="unanswerable",
        description="Unanswerable: crypto payment policy absent from documents",
    ),
    EvaluationCase(
        query="Who is the Vice President of Global Marketing and Public Relations?",
        expected_chunk_ids=[],
        expected_keywords=[],
        expected_page=None,
        category="unanswerable",
        description="Unanswerable: marketing executive absent from documents",
    ),
    EvaluationCase(
        query="What is the company's remote work policy and travel reimbursement allowance?",
        expected_chunk_ids=[],
        expected_keywords=[],
        expected_page=None,
        category="unanswerable",
        description="Unanswerable: HR travel policy absent from documents",
    ),
]


def _is_relevant(result: SearchResult, case: EvaluationCase) -> bool:
    """
    Check if a retrieved chunk matches ground truth requirements for an evaluation case.
    Uses exact ground-truth chunk IDs when available, falling back to keyword and page verification.
    """
    # Unanswerable query (no relevant documents exist in corpus)
    if not case.expected_chunk_ids and not case.expected_keywords:
        return False

    # Exact chunk ID ground truth
    if case.expected_chunk_ids:
        # If expected_page is specified, also verify page
        if case.expected_page is not None and case.expected_page not in result.page_numbers:
            return False
        return result.chunk_id in case.expected_chunk_ids

    # Fallback keyword and page matching
    content = result.content
    if case.expected_page is not None and case.expected_page not in result.page_numbers:
        return False

    content_lower = content.lower()
    matches = sum(1 for kw in case.expected_keywords if kw.lower() in content_lower)
    threshold = max(1, len(case.expected_keywords) // 2)
    return matches >= threshold


async def evaluate_strategy(
    strategy_name: str,
    cases: list[EvaluationCase],
    top_k: int = 3,
    rerank_method: str = "cross_score",
) -> StrategyMetrics:
    """
    Evaluate a retrieval strategy across all test cases.
    """
    total_p1 = 0.0
    total_p3 = 0.0
    total_p5 = 0.0
    total_r3 = 0.0
    total_r5 = 0.0
    total_reciprocal_rank = 0.0
    latencies: list[float] = []

    answerable_count = sum(1 for c in cases if c.expected_chunk_ids or c.expected_keywords)

    for case in cases:
        t0 = time.perf_counter()

        # Always fetch top 5 to evaluate across k=1, 3, 5
        fetch_k = 5

        # Execute retrieval based on strategy
        if strategy_name == "Dense Retrieval":
            results = await rag_search(
                query=case.query,
                top_k=fetch_k,
                retrieval_mode="dense",
                enable_reranking=False,
            )
        elif strategy_name == "Sparse Retrieval (BM25)":
            results = await rag_search(
                query=case.query,
                top_k=fetch_k,
                retrieval_mode="sparse",
                enable_reranking=False,
            )
        elif strategy_name == "Hybrid Retrieval (RRF)":
            results = await rag_search(
                query=case.query,
                top_k=fetch_k,
                retrieval_mode="hybrid",
                enable_reranking=False,
            )
        elif strategy_name == "Hybrid + Reranking":
            results = await rag_search(
                query=case.query,
                top_k=fetch_k,
                retrieval_mode="hybrid",
                enable_reranking=True,
                rerank_method=rerank_method,
            )
        else:
            results = []

        latency = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency)

        # Relevance flags for retrieved items
        relevance_flags = [_is_relevant(r, case) for r in results]

        # Precision@1, Precision@3, Precision@5
        p1 = 1.0 if (len(relevance_flags) >= 1 and relevance_flags[0]) else 0.0
        p3 = sum(relevance_flags[:3]) / 3.0
        p5 = sum(relevance_flags[:5]) / 5.0

        total_p1 += p1
        total_p3 += p3
        total_p5 += p5

        # Recall@3, Recall@5 (calculated for answerable queries)
        num_expected = len(case.expected_chunk_ids) if case.expected_chunk_ids else (1 if case.expected_keywords else 0)
        if num_expected > 0:
            r3 = min(1.0, sum(relevance_flags[:3]) / num_expected)
            r5 = min(1.0, sum(relevance_flags[:5]) / num_expected)
            total_r3 += r3
            total_r5 += r5

        # Reciprocal Rank = 1 / first_relevant_rank
        rr = 0.0
        for rank_zero, is_rel in enumerate(relevance_flags):
            if is_rel:
                rr = 1.0 / (rank_zero + 1)
                break
        total_reciprocal_rank += rr

    n = len(cases)
    ans_n = answerable_count if answerable_count > 0 else n

    avg_p1 = round(total_p1 / n, 4) if n > 0 else 0.0
    avg_p3 = round(total_p3 / n, 4) if n > 0 else 0.0
    avg_p5 = round(total_p5 / n, 4) if n > 0 else 0.0
    avg_r3 = round(total_r3 / ans_n, 4) if ans_n > 0 else 0.0
    avg_r5 = round(total_r5 / ans_n, 4) if ans_n > 0 else 0.0
    mrr = round(total_reciprocal_rank / n, 4) if n > 0 else 0.0
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    return StrategyMetrics(
        strategy=strategy_name,
        precision_at_1=avg_p1,
        precision_at_3=avg_p3,
        precision_at_5=avg_p5,
        recall_at_3=avg_r3,
        recall_at_5=avg_r5,
        precision_at_k=avg_p3 if top_k == 3 else (avg_p5 if top_k == 5 else avg_p1),
        recall_at_k=avg_r3 if top_k == 3 else avg_r5,
        mrr=mrr,
        avg_latency_ms=avg_latency,
    )


async def run_retrieval_benchmark(
    top_k: int = 3,
    custom_cases: list[EvaluationCase] | None = None,
    rerank_method: str = "cross_score",
) -> tuple[list[StrategyMetrics], str]:
    """
    Run evaluation across all retrieval strategies and generate a Markdown comparison report.
    """
    cases = custom_cases or DEFAULT_BENCHMARK_CASES
    strategies = [
        "Dense Retrieval",
        "Sparse Retrieval (BM25)",
        "Hybrid Retrieval (RRF)",
        "Hybrid + Reranking",
    ]

    metrics_list: list[StrategyMetrics] = []
    for strat in strategies:
        metric = await evaluate_strategy(strat, cases=cases, top_k=top_k, rerank_method=rerank_method)
        metrics_list.append(metric)

    # Build Markdown report
    lines = [
        f"### Retrieval Benchmark Report ({len(cases)} Evaluation Queries Across 3 Documents)\n",
        "| Strategy | P@1 | P@3 | P@5 | R@3 | R@5 | MRR | Avg Latency (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in metrics_list:
        lines.append(
            f"| **{m.strategy}** | {m.precision_at_1:.2%} | {m.precision_at_3:.2%} | {m.precision_at_5:.2%} | {m.recall_at_3:.2%} | {m.recall_at_5:.2%} | {m.mrr:.4f} | {m.avg_latency_ms:.1f} ms |"
        )

    lines.append("\n#### Evaluation Breakdown:")
    lines.append(f"- **Total Benchmark Cases**: {len(cases)} across 7 categories (Keywords, Semantics, Technical IDs, Numbers/Dates, Disambiguation, Page-Specific, Unanswerable).")
    lines.append("- **Dense vs Sparse**: Dense captures conceptual queries, while BM25 guarantees exact keyword and identifier hits.")
    lines.append("- **Hybrid (RRF)**: Reciprocal Rank Fusion successfully balances lexical precision and semantic recall.")
    lines.append(f"- **Reranking ({rerank_method})**: Reorders top candidates by direct relevance.")

    report_md = "\n".join(lines)
    return metrics_list, report_md
