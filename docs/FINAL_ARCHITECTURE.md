# Nexus AI — Final System Architecture

## 1. Three-Tier Service Topology

Nexus AI separates presentation, security/persistence, and AI orchestration into three decoupled services so that business secrets, inference keys, and vector stores remain strictly isolated from browser clients.

```mermaid
flowchart TB
    subgraph Client["Tier 1: Frontend SPA (React + TypeScript)"]
        UI["Workspace UI\n(Chat, Source Library, Inspector)"]
    end

    subgraph Gateway["Tier 2: Security & Persistence Gateway (Node.js + Express + TS)"]
        AUTH["Auth Middleware\n(Scrypt + JWT + Rate Limiter)"]
        DB[("Gateway SQLite (WAL)\nusers | conversations | messages | documents")]
        PROXY["SSE Stream & Multipart Proxy"]
    end

    subgraph AIService["Tier 3: AI Microservice (Python + FastAPI)"]
        SEC["Internal Key & Input Validator\n(X-Internal-API-Key, PDF Header, Prompt Fence)"]
        RAG["Custom Hybrid RAG Engine\n(ChromaDB + BM25 + RRF + Reranker)"]
        LC["LangChain LCEL Pipeline\n(ChatPromptTemplate + Chroma)"]
        LG["LangGraph Stateful Agent\n(StateGraph + AST Calc + HITL)"]
        ADAPTER["Configurable Inference Layer\n(Ollama / OpenAI-Compatible / Demo)"]
        CDB[("ChromaDB Persistent Vectors")]
        SDB[("SQLite Checkpointer (WAL)\nagent_checkpoints.db")]
    end

    UI -->|"Bearer JWT + JSON / FormData"| AUTH
    AUTH --> DB
    AUTH --> PROXY
    PROXY -->|"X-Internal-API-Key + user_id"| SEC
    SEC --> RAG
    SEC --> LC
    SEC --> LG
    RAG --> CDB
    LC --> CDB
    LG --> SDB
    LG --> RAG
    RAG --> ADAPTER
    LC --> ADAPTER
    LG --> ADAPTER
```

---

## 2. Document Ingestion & User-Partitioned Retrieval Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as React Frontend
    participant GW as Express Gateway
    participant AI as FastAPI AI Service
    participant DB as ChromaDB & BM25

    User->>UI: Upload PDF (<= 50MB)
    UI->>GW: POST /api/documents/upload (JWT + Multipart PDF)
    GW->>GW: Verify JWT, Check .pdf + %PDF magic header
    GW->>AI: POST /documents/upload (X-Internal-API-Key, user_id)
    AI->>AI: PyPDF page extraction -> Overlapping Chunking -> Embed
    AI->>DB: Upsert chunks with metadata {user_id, document_id, page_numbers}
    AI-->>GW: Return document_id, total_pages, total_chunks
    GW->>GW: Persist document ownership row in Gateway SQLite
    GW-->>UI: 201 Created (Indexed)

    User->>UI: Ask Question (Mode: Custom Hybrid RAG, Scoped Doc)
    UI->>GW: POST /api/chat/stream (JWT + query + conversation_id)
    GW->>GW: Verify document & conversation ownership
    GW->>AI: POST /rag/query/stream (user_id filter)
    AI->>DB: Dense Search (where user_id) + BM25 Search (filter user_id)
    AI->>AI: RRF Fusion -> Optional Rerank -> Wrap <untrusted_document_context>
    AI-->>GW: SSE metadata (sources/pages) + streamed LLM tokens
    GW->>GW: Save assistant message + citations in Gateway SQLite
    GW-->>UI: Stream tokens + Citations Inspector update
```

---

## 3. LangGraph Agentic Workflow

```mermaid
flowchart TD
    START([START]) --> AQ["analyze_query_node\n(Classify Intent & Check Staged Pending Action)"]

    AQ -->|"tool_calc / tool_metadata"| ET["execute_tools_node\n(AST Calculator / User Catalog)"]
    AQ -->|"tool_sensitive\n(No prior approval)"| HA["human_approval_node\n(Pause: interrupted_pending_approval)"]
    AQ -->|"tool_sensitive\n(Previously staged + approved)"| ET
    AQ -->|"retrieve_all / retrieve_specific"| RD["retrieve_documents_node\n(User-Scoped Hybrid Search)"]
    AQ -->|"direct"| GD["generate_direct_answer_node"]

    RD --> GR["grade_retrieval_node\n(Evaluate Context Sufficiency)"]
    GR -->|"sufficient OR retries exhausted"| GRA["generate_rag_answer_node\n(Grounded Answer + Citations)"]
    GR -->|"insufficient AND retry < max"| RQ["rewrite_query_node\n(Reformulate Query)"]
    RQ --> RD

    ET -->|"tool_calc / tool_metadata"| GD
    ET -->|"tool_sensitive (clears pending_action)"| VR["validate_response_node"]

    HA -->|"approved & pending"| ET
    HA -->|"pending / rejected"| VR

    GRA --> VR
    GD --> VR
    VR --> FINISH([END])
```

---

## 4. Database & Model Interactions

| Store | Engine | Owner | Purpose | Isolation Key |
|---|---|---|---|---|
| **Gateway DB** | SQLite (WAL) | `backend/nodejs` | Users, conversations, messages, citations, document metadata | `user_id` |
| **Vector Store** | ChromaDB | `ai-service` | 768-dim semantic embeddings + chunk text + page metadata | `metadata.user_id` |
| **Lexical Store** | In-Memory BM25Okapi | `ai-service` | Exact keyword/code scoring synced on startup from ChromaDB | `IndexedDocument.user_id` |
| **Agent Checkpoints** | SQLite (WAL, `AsyncSqliteSaver`) | `ai-service` | Full `AgentState` persistence across HTTP calls & process restarts | `thread_id` (`userId:convId`) |

---

## 5. Inference Configuration Layer

All LLM and embedding calls route through `app/inference.py`, `app/llm.py`, and `app/embeddings.py`, controlled solely via environment variables:

1. **`ollama` (Default):** Private local inference via `llama3.2:3b` and `nomic-embed-text`.
2. **`openai_compatible`:** Connects to Groq, OpenRouter, Together AI, vLLM, or OpenAI via `LLM_BASE_URL` + `LLM_API_KEY`.
3. **`demo`:** Zero-cost extractive deterministic fallback for CPU-only demonstration hosts when no GPU runtime is connected.
