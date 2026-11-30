# Nexus AI — Enterprise Knowledge & Agentic AI Assistant

**Nexus AI** is a full-stack, multi-tenant Enterprise Knowledge Assistant combining **Hybrid Retrieval-Augmented Generation (RAG)**, **LangChain LCEL**, and **Stateful LangGraph Agent Workflows** behind a secure **Node.js + Express + TypeScript Gateway** and a **React + TypeScript Dark SaaS Interface**.

Everything runs **100% locally via Ollama** (`llama3.2:3b` + `nomic-embed-text`) or connects cleanly to any OpenAI-compatible inference provider via environment variables.

---

## Key Capabilities

- **Modern Dark SaaS Workspace:** Streaming responses (`SSE`), persistent conversation history, responsive mobile/desktop navigation, suggested prompts, and clear Document-Grounded vs. General response badges.
- **Verifiable Page Citations:** Every document-grounded answer surfaces exact filenames, 1-based page numbers, relevance scores, and text excerpts in a dedicated Response Inspector panel—never fabricated citations.
- **Selectable AI Engines:** Choose per query between:
  - **Agentic Mode (LangGraph):** Cyclic `StateGraph` with dynamic intent routing, AST-sandboxed calculator, metadata catalog tool, retrieval grading & query-rewrite retries, and Human-in-the-Loop (HITL) approval gates.
  - **Custom Advanced RAG:** Dense (`ChromaDB` + `nomic-embed-text`) + Sparse (`BM25Okapi`) hybrid retrieval fused via Reciprocal Rank Fusion (`RRF`), optional LLM query rewriting, and post-retrieval reranking.
  - **LangChain RAG:** Parallel LCEL (`ChatPromptTemplate | ChatOllama | StrOutputParser`) pipeline sharing the same ChromaDB index.
  - **General Chat:** Direct streaming conversation without document retrieval.
- **Multi-Tenant Security & Isolation:** Scrypt password hashing, JWT authentication, per-route rate limiting, strict `user_id` isolation across conversations, PDF uploads, ChromaDB vectors, BM25 index, and LangGraph checkpoints, plus PDF magic-header validation and indirect prompt-injection framing.

---

## System Architecture

```mermaid
flowchart LR
    U["Browser (React + TypeScript + Tailwind)"] -->|"HTTPS / SSE"| G["API Gateway (Node.js + Express + TS :4000)"]
    G -->|"Auth, Rate Limit, History"| GDB[("SQLite WAL\n(Users, Chats, Docs)")]
    G -->|"X-Internal-API-Key + user_id"| AI["AI Service (Python + FastAPI :8000)"]
    AI -->|"Dense Vectors (768-dim)"| CDB[("ChromaDB\n(User-Partitioned Chunks)")]
    AI -->|"Sparse Keywords"| BM["In-Memory BM25Okapi Index"]
    AI -->|"Agent State Checkpoints"| LDB[("SQLite WAL\n(AsyncSqliteSaver)")]
    AI -->|"Configurable Adapter"| INF["Ollama Local / OpenAI-Compatible / Demo"]
```

---

## Repository Structure

```text
NexusAi/
├── frontend/                  # React 19 + TypeScript + Vite + Tailwind CSS v4 SPA
├── backend/nodejs/            # Express + TypeScript API Gateway (Auth, Isolation, Persistence)
├── ai-service/                # FastAPI AI Service (RAG, Hybrid Search, LangChain, LangGraph)
│   ├── app/                   # Core Python modules & inference configuration layer
│   ├── demo_corpus/           # 4 prebuilt enterprise sample PDFs (Overview, HR, Tech, Security)
│   ├── tests/                 # Pytest unit, integration, security & restart persistence suite
│   ├── create_demo_corpus.py  # Generates the 4 enterprise sample PDFs
│   └── load_demo_corpus.py    # Repeatable CLI loader into ChromaDB + BM25
├── docs/                      # Architecture, Security, Deployment, Demo Script & Limitations
├── docker-compose.yml         # Multi-container orchestration with private internal network
├── .env.example               # Production environment template
└── start-local.ps1            # Windows PowerShell launcher for local 3-service stack
```

---

## Quick Start (Local Development)

### Prerequisites
- **Python 3.10+** (tested with 3.14)
- **Node.js 22+ / 24+** (`node:sqlite` built-in on Node 24)
- **Ollama** installed locally with models pulled:
  ```powershell
  ollama pull llama3.2:3b
  ollama pull nomic-embed-text
  ```

### 1. Python AI Service (`:8000`)
```powershell
cd ai-service
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Optional: preload the 4 enterprise sample PDFs for the demo user
python load_demo_corpus.py --user-id user_demo_nexusai
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Node.js API Gateway (`:4000`)
```powershell
cd backend/nodejs
npm install
Copy-Item .env.example .env
npm run dev
```

### 3. React Frontend (`:5173`)
```powershell
cd frontend
npm install
npm run dev
```

Or run all three services together on Windows:
```powershell
.\start-local.ps1
```

Open **http://localhost:5173** and click **"Launch Live Demo Workspace"** (or register a private account).

---

## Docker Deployment

See [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) for local Docker Compose (`docker compose up --build`) and cloud hosting instructions (Vercel + Render/Railway + Groq/Ollama GPU host).

---

## Documentation Index

- **[docs/FINAL_ARCHITECTURE.md](docs/FINAL_ARCHITECTURE.md)** — Complete system diagrams, RAG ingestion/retrieval flow, and LangGraph workflow.
- **[docs/TECHNICAL_FEATURES.md](docs/TECHNICAL_FEATURES.md)** — Deep dive into Hybrid Search, RRF, Query Rewriting, Reranking, LangChain, and LangGraph.
- **[docs/SECURITY.md](docs/SECURITY.md)** — Security design, tenant isolation, AST calculator hardening, HITL defenses, and prompt-injection protection.
- **[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)** — Docker Compose, environment variables, and hosted deployment trade-offs.
- **[docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)** — 5-minute presentation script, resume bullets, GitHub summary, and interview Q&A.
- **[docs/PROJECT_LIMITATIONS.md](docs/PROJECT_LIMITATIONS.md)** — Honest assessment of architectural trade-offs and future roadmap.
