# Nexus AI — Project Limitations & Future Improvements

This document provides an honest engineering assessment of current trade-offs and known limitations in Nexus AI.

---

## 1. Inference & Hardware Trade-Offs
- **Local Model Size (`llama3.2:3b`):** While `llama3.2:3b` runs reliably within 4 GB VRAM on consumer GPUs (e.g., RTX 3050 Ti), smaller 3B models can occasionally struggle with complex multi-hop reasoning compared to 70B frontier models. Mitigation: `LLM_PROVIDER=openai_compatible` allows pointing to larger hosted models via `.env` without code changes.
- **Free-Tier Hosting Limits:** Local Llama inference cannot run inside free 512 MB CPU-only PaaS containers. Public cloud deployments require either a hosted OpenAI-compatible provider (e.g., Groq free tier), a paid GPU/RAM VPS, or the built-in `demo` extractive fallback mode.

## 2. Document Processing Scope
- **Text-Based PDFs Only:** PDF extraction uses `pypdf`. Scanned, image-only PDFs or complex multi-column tables without embedded text layers cannot be extracted without an OCR stage (e.g., Tesseract / PaddleOCR).
- **Synchronous Indexing on Upload:** Large PDFs (>20 pages) block the upload HTTP call while generating chunk embeddings sequentially. Future improvement: move ingestion to a background task queue (Celery/BullMQ) with WebSocket/SSE indexing progress.

## 3. Storage & Horizontal Scaling
- **Single-Node SQLite & ChromaDB:** Gateway state (`nexus_gateway.db`), LangGraph checkpoints (`agent_checkpoints.db`), and ChromaDB (`chroma_data/`) all use persistent local disk storage in WAL/embedded mode. This provides zero-config reliability for single-host deployments, but horizontal scaling across multiple backend replicas requires migrating SQLite to PostgreSQL and ChromaDB to a client-server vector cluster (Qdrant/pgvector/Chroma server).
- **In-Memory BM25 Synchronization:** The BM25 index loads chunks into memory from ChromaDB on startup (`sync_bm25_from_vector_store`). Beyond ~100,000 chunks, an external full-text search engine (e.g., PostgreSQL `tsvector` or OpenSearch) would reduce memory footprint.

## 4. Security & Governance Scope
- **JWT Revocation:** Stateless JWTs (`24h` expiry) are cleared client-side on logout; adding a Redis token denylist or short-lived refresh rotation would allow instant server-side revocation.
- **MFA & SSO:** Enterprise SAML/OIDC SSO and hardware WebAuthn MFA are outside the scope of the MVP Gateway and planned for production enterprise rollouts.
- **Docker Local Execution Note:** Dockerfiles, `.dockerignore` files, and `docker-compose.yml` are fully authored, though Docker Desktop is not installed on the current local Windows workstation.
