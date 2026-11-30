# Nexus AI — Project Roadmap

## Phase 1: Local LLM Integration ✅

- [x] Project structure and development environment
- [x] Python virtual environment with FastAPI
- [x] Ollama integration (llama3.2:3b)
- [x] Chat endpoint (complete response)
- [x] Streaming endpoint (SSE)
- [x] Conversation history support (in-memory)
- [x] Configurable system prompt
- [x] Health check with Ollama & model status
- [x] Basic test suite
- [x] API documentation (Swagger UI)

---

## Phase 2: RAG Implementation ✅ *(Current)*

- [x] PDF document upload and validation
- [x] Text extraction with page-level metadata
- [x] Text chunking with configurable size and overlap
- [x] Embedding generation (nomic-embed-text via Ollama)
- [x] ChromaDB vector store (persistent)
- [x] Similarity search and retrieval
- [x] Context injection into LLM prompts
- [x] Source references in responses
- [x] Document management (upload, list, delete)
- [x] RAG query endpoint with citations
- [x] RAG search endpoint (retrieval without generation)
- [x] Duplicate document detection
- [x] Comprehensive test suite (unit + integration)
- [x] RAG architecture documentation

---

## Phase 3: Advanced RAG ✅ *(Current)*

- [x] Hybrid search (combining dense vector embeddings + BM25Okapi keywords)
- [x] Reciprocal Rank Fusion (RRF) for principled score and rank aggregation
- [x] Conversational Query Rewriting with local Llama 3.2 3B
- [x] Post-retrieval Reranking stage (deep relevance scoring)
- [x] Metadata filtering (document ID, document name, page number)
- [x] Empirical evaluation dataset and benchmark runner (Precision@K, Recall@K, MRR)
- [x] Backward-compatible API extensions (`/rag/query`, `/rag/search`, `/rag/evaluate`)
- [x] Complete test suite (53/53 tests passed)
- [x] Advanced RAG architecture documentation (`docs/ADVANCED_RAG.md`)

---

## Phase 4: LangChain Integration ✅ *(Completed)*

- [x] LangChain Chat Models (`ChatOllama`) with custom fallback
- [x] LangChain Embeddings (`OllamaEmbeddings`) with verified 1.0 cosine similarity
- [x] LangChain Document Loaders (`PyPDFLoader`) with 1-based page metadata
- [x] RecursiveCharacterTextSplitter with comparative analysis against custom chunker
- [x] LangChain Chroma vector store adapter sharing underlying database
- [x] Retrieval chains via LangChain Expression Language (LCEL)
- [x] ChatPromptTemplate and StrOutputParser integration
- [x] Selectable dual-pipeline architecture (`pipeline: "custom" | "langchain"`)
- [x] Empirical comparative benchmark (32 queries across 3 documents)
- [x] Comprehensive documentation in `docs/LANGCHAIN_GUIDE.md`

---

## Phase 5: LangGraph & Agentic AI ✅ *(Completed)*

- [x] Multi-step agent workflows with LangGraph (`StateGraph`, `AgentState`, discrete node functions)
- [x] Intent classification and dynamic routing (direct answers, math tools, metadata inspection, document RAG, sensitive actions)
- [x] Controlled tool-using agents (hybrid search, specific document search, metadata listing, AST-evaluated calculator)
- [x] Safe AST calculation evaluation (zero arbitrary code execution, operator whitelist)
- [x] Cyclic retrieval refinement (retrieval grading, query rewriting, bounded retry limit)
- [x] Human-in-the-loop approval flows (execution interruption, state persistence, resumed execution upon authorization)
- [x] Agent conversational memory and checkpointing (`MemorySaver`, `thread_id` sessions)
- [x] New API endpoint: `POST /agent/chat` with execution step tracing, tool auditing, and citations
- [x] Comprehensive test suite (81/81 tests passed across unit, integration, AST security, and workflow tests)
- [x] Comprehensive architecture documentation (`docs/LANGGRAPH_GUIDE.md`)

---

## Phase 5.1: Agent Reliability & Persistence Audit ✅ *(Completed)*

- [x] Durable SQLite Checkpoint Persistence (`AsyncSqliteSaver`, WAL mode, `agent_checkpoints.db`)
- [x] FastAPI lifespan management (`@asynccontextmanager lifespan`) with clean startup setup and shutdown connection draining
- [x] Asyncio event loop isolation (loop-keyed app/saver cache preventing lock collisions across pytest, ASGI threads, and workers)
- [x] Genuine OS process-restart verification (Process A stages action, cleanly terminates; Process B resumes thread and executes)
- [x] AST Calculator security hardening (200-char limit, 50-node limit, 10-depth limit, max exponent 100, max magnitude 1e15, zero division/modulo checks, complex number rejection, boolean rejection)
- [x] Human-in-the-loop bypass protection (API cannot pre-approve un-staged actions)
- [x] Human-in-the-loop replay protection (executed actions cleared from state; replayed approvals cannot re-execute)
- [x] Rejection handling & thread isolation across concurrent conversations
- [x] Agent observability and privacy (added `duration_ms` and `retry_count` metrics; trace data sanitized)
- [x] Complete test suite passing: 101/101 tests (62 Phase 1–4 API/RAG tests + 39 Phase 5/5.1 Agent tests)

---

## Phase 6: Production Deployment & Evaluation

- [ ] React frontend
- [ ] Node.js backend API gateway
- [ ] PostgreSQL persistent storage
- [ ] Redis caching and session management
- [ ] Docker containerization
- [ ] Authentication and authorization
- [ ] Rate limiting and usage tracking
- [ ] Monitoring and logging
- [ ] LLM evaluation and quality metrics
- [ ] Performance optimization
