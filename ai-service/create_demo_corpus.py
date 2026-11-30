"""
Generate the cohesive, non-confidential NexusCorp enterprise demonstration corpus
for Nexus AI presentations and end-to-end verification.

Creates 4 structured multi-page PDFs inside ./demo_corpus/:
1. 01_nexuscorp_overview_fy2025.pdf
2. 02_hr_remote_work_and_benefits.pdf
3. 03_project_orion_product_spec.pdf
4. 04_information_security_policy.pdf
"""

from __future__ import annotations

from pathlib import Path
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_multi_page_pdf(output_path: Path, pages: list[tuple[str, list[str]]]) -> None:
    writer = PdfWriter()
    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    resources = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font_dict,
        })
    })

    for page_idx, (heading, lines) in enumerate(pages):
        writer.add_blank_page(width=612, height=792)
        ops = [f"BT /F1 13 Tf 50 735 Td ({_pdf_escape(heading)}) Tj ET"]
        y = 700
        for line in lines:
            ops.append(f"BT /F1 10 Tf 50 {y} Td ({_pdf_escape(line)}) Tj ET")
            y -= 22
        stream = DecodedStreamObject()
        stream.set_data(" ".join(ops).encode("latin-1", errors="replace"))
        writer.pages[page_idx][NameObject("/Contents")] = stream
        writer.pages[page_idx][NameObject("/Resources")] = resources

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        writer.write(f)
    print(f"Created {output_path.name} ({len(pages)} pages)")


def generate_demo_corpus(output_dir: Path | None = None) -> list[Path]:
    target_dir = output_dir or (Path(__file__).parent / "demo_corpus")
    target_dir.mkdir(parents=True, exist_ok=True)

    docs: dict[str, list[tuple[str, list[str]]]] = {
        "01_nexuscorp_overview_fy2025.pdf": [
            (
                "NexusCorp Company Overview and Financial Summary FY2025 - Page 1",
                [
                    "Organization Profile: NexusCorp Inc. builds private enterprise knowledge and agentic AI platforms.",
                    "Headquarters: Bahnhofstrasse 42, Zurich, Switzerland; US Engineering Hub in Austin, Texas.",
                    "Executive Leadership: Chief Executive Officer Dr. Elena Rostova; Chief Technology Officer Marcus Vance.",
                    "FY2025 Q3 Revenue: NexusCorp recorded $450,000 in recognized enterprise licensing revenue in Q3.",
                    "Annual Recurring Revenue: FY2025 closing ARR reached $1.85 million across 38 enterprise customers.",
                    "Operating Margin: Gross software margin improved to 84 percent following local inference optimizations.",
                    "Headcount: 46 full-time engineers, researchers, and enterprise customer reliability specialists.",
                ],
            ),
            (
                "NexusCorp Strategic Roadmap and Global Operations - Page 2",
                [
                    "Primary Product: Nexus AI Enterprise Assistant combining Hybrid RAG and LangGraph orchestration.",
                    "Regional Presence: EMEA headquarters in Zurich, North America R&D in Austin, APAC sales office in Tokyo.",
                    "Strategic Focus 2026: Zero-trust multi-tenant workspace isolation and deterministic audit trails.",
                    "Customer Retention: Net Dollar Retention stood at 118 percent across annual enterprise contracts.",
                    "Compliance Posture: SOC 2 Type II audit completed in October 2025 with zero critical exceptions.",
                ],
            ),
        ],
        "02_hr_remote_work_and_benefits.pdf": [
            (
                "NexusCorp People Operations: Hybrid and Remote Work Policy - Page 1",
                [
                    "Policy ID: HR-POL-2025-V2, Effective January 1, 2025 across all NexusCorp global offices.",
                    "Hybrid Schedule: Full-time employees may work remotely up to 3 days per week by default.",
                    "Core Collaboration Hours: Mandatory synchronous availability between 10:00 AM and 3:00 PM local time.",
                    "Team Coordination: Engineering leads coordinate anchor in-office days for architecture design reviews.",
                    "Remote Pre-Approval: Extended remote work outside a home region (>2 weeks) requires manager pre-approval.",
                    "Workspace Stipend: Every new hire receives a one-time $1,200 home office ergonomics equipment allowance.",
                ],
            ),
            (
                "NexusCorp Time Off, Learning Benefits and Performance - Page 2",
                [
                    "Paid Time Off (PTO): Employees receive 22 days of paid vacation annually plus 10 local public holidays.",
                    "Learning & Development Budget: Annual $2,500 stipend per employee for conferences, books, and courses.",
                    "Parental Leave: 16 weeks of 100 percent paid parental leave available to all primary and secondary caregivers.",
                    "Performance Calibration: Conducted semi-annually in June and December focusing on delivery impact.",
                    "Equipment Security: Company-issued laptops must retain full-disk FileVault or BitLocker encryption.",
                ],
            ),
        ],
        "03_project_orion_product_spec.pdf": [
            (
                "Project Orion Technical Architecture Specification (ENG-SPEC-V4) - Page 1",
                [
                    "System Overview: Project Orion powers the Nexus Agent Engine v2.4 with dual RAG and LangGraph routing.",
                    "Local Language Model: Uses Llama 3.2 3B via Ollama (or configurable OpenAI-compatible hosted APIs).",
                    "Embedding Model: Generates 768-dimensional semantic vectors using nomic-embed-text.",
                    "Vector Storage: Persistent ChromaDB collection configured with cosine distance and HNSW indexing.",
                    "Sparse Lexical Index: Custom BM25Okapi retriever parameterized with k1=1.5 and b=0.75.",
                    "Hybrid Fusion: Reciprocal Rank Fusion (RRF) merges dense and sparse rankings with constant k=60.",
                    "Principal Systems Architect: Core retrieval and fusion engine architected by Liam Thorne.",
                ],
            ),
            (
                "Project Orion Agent Workflow and Latency Benchmarks - Page 2",
                [
                    "Stateful Checkpointing: LangGraph StateGraph persists checkpoints to SQLite in WAL mode across restarts.",
                    "Safety Controls: Mathematical queries route through an AST-validated calculator (max 200 chars, exp<=100).",
                    "Human-in-the-Loop Gate: Sensitive export actions pause execution until explicit operator approval.",
                    "BM25 Latency Benchmark: Average sparse keyword lookup executes in 35 milliseconds for top-10 candidates.",
                    "Dense Search Benchmark: Average vector embedding + ChromaDB lookup completes in 850 milliseconds.",
                    "Hardware Baseline: Verified on 16GB system RAM and NVIDIA RTX 3050 Ti GPU (4GB VRAM).",
                ],
            ),
        ],
        "04_information_security_policy.pdf": [
            (
                "NexusCorp Information Security Policy (SEC-POL-2024-V3) - Page 1",
                [
                    "Policy Governance: Ratified November 15, 2024 by Chief Information Security Officer Dr. Aris Thorne.",
                    "Encryption at Rest: Customer PDFs, gateway SQLite databases, and vector indices use AES-256-GCM.",
                    "Encryption in Transit: All external endpoints enforce TLS 1.3 with Curve25519 and RSA-4096 certificates.",
                    "Authentication Standard: Multi-Factor Authentication (MFA) via FIDO2 WebAuthn hardware keys is mandatory.",
                    "Session & Lockout Controls: Web sessions expire after 15 minutes inactivity; 3 failed logins lock 30 minutes.",
                    "Tenant Isolation: Every document chunk and conversation thread carries mandatory user_id partitioning.",
                ],
            ),
            (
                "Security Incident Response SLAs and Disaster Recovery - Page 2",
                [
                    "Incident Severity SEV-1: Critical outages or suspected unauthorized access require 15-minute triage SLA.",
                    "Engineering Escalation: On-call Level 2 engineering escalation must engage within 30 minutes.",
                    "Resolution Target: Mean Time To Resolution (MTTR) target for SEV-1 incidents is strictly under 45 minutes.",
                    "Patch SLA: Critical CVEs (CVSS >= 9.0 such as CVE-2024-8891) must be remediated within 24 hours.",
                    "Disaster Recovery: Zurich primary cluster replicates synchronously to Reykjavik with RPO=0 and RTO=12 minutes.",
                    "Service Uptime SLA: NexusCorp guarantees 99.99 percent monthly availability across enterprise production nodes.",
                ],
            ),
        ],
    }

    created: list[Path] = []
    for filename, pages in docs.items():
        path = target_dir / filename
        _build_multi_page_pdf(path, pages)
        created.append(path)
    return created


if __name__ == "__main__":
    generate_demo_corpus()
