"""Script to create a rich multi-document PDF corpus for retrieval evaluation."""
import os
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

def create_security_policy_pdf(output_path: str):
    writer = PdfWriter()

    # Page 1: Information Security Policy & Encryption Architecture
    writer.add_blank_page(width=612, height=792)
    p1_content = (
        "BT /F1 12 Tf 50 720 Td (NexusCorp Information Security Policy and Cryptographic Architecture - Doc SEC-POL-2024-V3) Tj ET "
        "BT /F1 10 Tf 50 690 Td (Policy Version: 3.2, Ratified on November 15, 2024 by Chief Information Security Officer Dr. Aris Thorne.) Tj ET "
        "BT /F1 10 Tf 50 670 Td (Data At Rest Encryption: All customer documents and vector databases must be encrypted using AES-256-GCM.) Tj ET "
        "BT /F1 10 Tf 50 650 Td (Data In Transit Encryption: Mandatory TLS 1.3 transport security using Curve25519 and RSA-4096 keys.) Tj ET "
        "BT /F1 10 Tf 50 630 Td (Cryptographic modules are audited for compliance with FIPS 140-3 Level 3 certification standards.) Tj ET "
        "BT /F1 10 Tf 50 610 Td (Key Management: Master root keys are automatically rotated every 90 days via dedicated Hardware Security Modules HSM.) Tj ET "
        "BT /F1 10 Tf 50 590 Td (Authentication Policy: Multi-Factor Authentication MFA is mandatory for all personnel using FIDO2 WebAuthn keys.) Tj ET "
        "BT /F1 10 Tf 50 570 Td (Access Control Model: Granular Role-Based Access Control RBAC enforces strict least-privilege principles.) Tj ET "
        "BT /F1 10 Tf 50 550 Td (Session Security: Enterprise application sessions timeout after 15 minutes of user inactivity.) Tj ET "
        "BT /F1 10 Tf 50 530 Td (Lockout Threshold: A maximum of 3 consecutive failed login attempts triggers an immediate 30-minute lockout.) Tj ET "
        "BT /F1 10 Tf 50 510 Td (Data Retention Schedule: Financial transaction ledgers are retained for 7 years in cold storage.) Tj ET "
        "BT /F1 10 Tf 50 490 Td (Operational Server Logs: Access logs and network telemetry are retained for exactly 90 days before secure purge.) Tj ET "
        "BT /F1 10 Tf 50 470 Td (Compliance: Aligns with international privacy standards including GDPR Article 32 and CCPA requirements.) Tj ET "
    )
    stream1 = DecodedStreamObject()
    stream1.set_data(p1_content.encode("latin-1"))
    writer.pages[0][NameObject("/Contents")] = stream1

    # Page 2: Incident Response, Vulnerability SLAs & Infrastructure
    writer.add_blank_page(width=612, height=792)
    p2_content = (
        "BT /F1 12 Tf 50 720 Td (NexusCorp Security Incident Response, SLAs, and Vulnerability Management - Page 2) Tj ET "
        "BT /F1 10 Tf 50 690 Td (Incident Classification: Critical outages and breaches are classified as SEV-1 emergency events.) Tj ET "
        "BT /F1 10 Tf 50 670 Td (Incident Response SLA: Level 1 on-call security response within 15 minutes of alarm trigger.) Tj ET "
        "BT /F1 10 Tf 50 650 Td (Engineering Escalation: Level 2 engineering escalation must be initiated within 30 minutes of triage.) Tj ET "
        "BT /F1 10 Tf 50 630 Td (Resolution Metric: SEV-1 Mean Time To Resolution MTTR target is strictly under 45 minutes.) Tj ET "
        "BT /F1 10 Tf 50 610 Td (System Availability: NexusCorp enterprise SLA guarantees 99.99 percent availability across production nodes.) Tj ET "
        "BT /F1 10 Tf 50 590 Td (Vulnerability Remediation: Critical CVEs with CVSS 9.0 or higher such as CVE-2024-8891 must be patched in 24 hours.) Tj ET "
        "BT /F1 10 Tf 50 570 Td (High severity vulnerabilities must be remediated within 7 days, and medium severity within 30 days.) Tj ET "
        "BT /F1 10 Tf 50 550 Td (Disaster Recovery Failover: Primary Zurich facility failover to Reykjavik data center achieves RTO of 12 minutes.) Tj ET "
        "BT /F1 10 Tf 50 530 Td (Recovery Point Objective: Disaster recovery synchronization maintains RPO of 0 seconds with synchronous replication.) Tj ET "
        "BT /F1 10 Tf 50 510 Td (Bug Bounty Program: Awarded $125,000 across 42 verified vulnerability submissions in FY2024.) Tj ET "
        "BT /F1 10 Tf 50 490 Td (Security Operations Center: The 24/7 global SOC monitoring center is directed by Kendra Shaw.) Tj ET "
    )
    stream2 = DecodedStreamObject()
    stream2.set_data(p2_content.encode("latin-1"))
    writer.pages[1][NameObject("/Contents")] = stream2

    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    resources = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font_dict
        })
    })
    writer.pages[0][NameObject("/Resources")] = resources
    writer.pages[1][NameObject("/Resources")] = resources

    with open(output_path, "wb") as f:
        writer.write(f)
    print(f"Created {output_path}")

def create_product_spec_pdf(output_path: str):
    writer = PdfWriter()

    # Page 1: Technical Architecture & Specs
    writer.add_blank_page(width=612, height=792)
    p1_content = (
        "BT /F1 12 Tf 50 720 Td (NexusCorp Project Orion Technical Architecture Specification - Doc ENG-SPEC-V4) Tj ET "
        "BT /F1 10 Tf 50 690 Td (System Overview: Project Orion runs the Nexus Agent Engine version 2.4 on local Ollama runtimes.) Tj ET "
        "BT /F1 10 Tf 50 670 Td (Inference Model: Generation uses Llama 3.2 3B running locally with 128k context support.) Tj ET "
        "BT /F1 10 Tf 50 650 Td (Embedding Architecture: Semantic vectors generated via nomic-embed-text with 768 dimensions.) Tj ET "
        "BT /F1 10 Tf 50 630 Td (Vector Database: Local persistent ChromaDB with cosine similarity indexing and HNSW graph traversal.) Tj ET "
        "BT /F1 10 Tf 50 610 Td (Lexical Search: BM25Okapi sparse retrieval implemented with parameters k1=1.5 and b=0.75.) Tj ET "
        "BT /F1 10 Tf 50 590 Td (Hybrid Fusion: Reciprocal Rank Fusion RRF combines rankings using constant k=60.) Tj ET "
        "BT /F1 10 Tf 50 570 Td (Hardware Profile: Minimum system requirement is 16GB RAM and NVIDIA RTX 3050 Ti with 4GB VRAM.) Tj ET "
        "BT /F1 10 Tf 50 550 Td (API Architecture: Asynchronous FastAPI server running on Uvicorn with HTTP and SSE streaming endpoints.) Tj ET "
        "BT /F1 10 Tf 50 530 Td (Search Benchmarks: BM25 keyword search latency averages 35 milliseconds for top-10 retrieval.) Tj ET "
        "BT /F1 10 Tf 50 510 Td (Dense Search Benchmarks: Dense vector retrieval latency averages 850 milliseconds on GPU embeddings.) Tj ET "
        "BT /F1 10 Tf 50 490 Td (Principal Systems Architect: The core Orion architecture was designed by engineer Liam Thorne.) Tj ET "
    )
    stream1 = DecodedStreamObject()
    stream1.set_data(p1_content.encode("latin-1"))
    writer.pages[0][NameObject("/Contents")] = stream1

    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    resources = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font_dict
        })
    })
    writer.pages[0][NameObject("/Resources")] = resources

    with open(output_path, "wb") as f:
        writer.write(f)
    print(f"Created {output_path}")

if __name__ == "__main__":
    create_security_policy_pdf("sample_security_policy.pdf")
    create_product_spec_pdf("sample_product_spec.pdf")
