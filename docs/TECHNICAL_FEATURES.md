# Nexus AI — Technical Features & AI Engineering Deep Dive

## 1. Hybrid Retrieval & Reciprocal Rank Fusion (RRF)

Baseline semantic search relies solely on dense cosine similarity. While strong at synonyms, dense bi-encoders struggle with rare identifiers (`SEC-POL-2024-V3`), dollar figures (`$450,000`), and error codes (`CVE-2024-8891`).

Nexus AI solves this in `ai-service/app/hybrid_retriever.py`:
1. **Dense Vector Retrieval (`ChromaDB` + `nomic-embed-text`):** Converts text into 768-dimensional embeddings indexed with HNSW cosine similarity.
2. **Sparse Lexical Retrieval (`BM25Okapi`):** Custom from-scratch TF-IDF + length normalization (`k1 = 1.5`, `b = 0.75`) preserving currency symbols, version tags, and hyphenated identifiers. Automatically synchronized from ChromaDB on server startup and mutations.
3. **Reciprocal Rank Fusion (RRF):** Combines both ranked lists without incompatible score scaling:
   $$\text{RRF}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{w_m}{k + \text{rank}_m(d)}, \quad k = 60$$

---

## 2. Conversational Query Rewriting & Post-Retrieval Reranking

- **Query Rewriting (`app/query_rewriter.py`):** Uses lightweight pronoun/elliptical heuristics (`it`, `its`, `where?`, etc.) to skip unnecessary LLM latency on standalone queries, while rewriting ambiguous follow-ups into self-contained standalone queries using recent conversation turns.
- **Reranking (`app/reranker.py`):** Supports both LLM pointwise scoring (`0-10` relevance scale) and deterministic lexical-semantic cross-scoring (`cross_score`) for latency-sensitive agent paths.

---

## 3. Parallel LangChain LCEL Implementation

Nexus AI intentionally maintains both **Custom Advanced RAG** and **LangChain RAG** (`pipeline: "custom" | "langchain"`):
- Uses `ChatOllama`, `OllamaEmbeddings`, `PyPDFLoader`, `RecursiveCharacterTextSplitter`, and `langchain-chroma` sharing the exact same ChromaDB collection (`nexus_documents`).
- Vector compatibility was empirically verified at $1.000000$ cosine similarity across 768 dimensions.

---

## 4. Stateful LangGraph Agentic Workflow

Implemented across `agent_state.py`, `agent_nodes.py`, `agent_tools.py`, `agent_prompts.py`, and `agent_graph.py`:

- **Intent Router (`analyze_query_node`):** Routes dynamically across `direct`, `tool_calc`, `tool_metadata`, `retrieve_specific`, `retrieve_all`, and `tool_sensitive`.
- **Self-Healing Cyclic RAG (`grade_retrieval_node` -> `rewrite_query_node`):** If retrieved chunks fail sufficiency checks, the agent rewrites the query and re-retrieves up to `max_retries = 2` before returning a best-effort or explicit refusal response.
- **Safe AST Calculator (`calculate_tool`):** Evaluates arithmetic using Python `ast.parse(mode="eval")` with zero `eval()`/`exec()`. Enforces strict limits: max 200 chars, max 50 AST nodes, max 10 depth, exponent $\le 100$, magnitude $\le 10^{15}$.
- **Durable SQLite Checkpointing (`AsyncSqliteSaver`):** Checkpoints full `AgentState` in WAL mode (`agent_checkpoints.db`), bound cleanly to FastAPI's `lifespan` and an event-loop-isolated registry (`_loop_agents`) so multi-turn memory and paused human approvals survive process restarts.
- **Human-in-the-Loop (HITL):** Sensitive actions (e.g., `export_document_summary`) pause at `human_approval_node`, returning `pending_action` to the React UI so an operator can explicitly approve or reject resumption.
