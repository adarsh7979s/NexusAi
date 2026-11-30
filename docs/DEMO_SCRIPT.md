# Nexus AI — Five-Minute Presentation & Portfolio Kit

## Part A: Five-Minute Live Demonstration Script

### Minute 0:00 – 0:45 | Problem Statement & Landing Overview
- Open `http://localhost:5173` (or live URL).
- **Talk Track:** *"Enterprise teams want ChatGPT-like speed over internal PDFs—HR policies, security rules, financials—without leaking sensitive documents to public cloud APIs or suffering LLM hallucinations. Nexus AI solves this with a three-tier full-stack platform: a React + TypeScript SaaS UI, a Node.js security gateway, and a Python FastAPI AI engine running local Llama 3.2 3B + `nomic-embed-text`."*
- Click **"Launch Live Demo Workspace"** (logs in `demo@nexusai.local` and ensures the 4 enterprise sample PDFs are indexed).

### Minute 0:45 – 1:45 | Source Library & Upload Validation
- Navigate to **Source Library** in the left sidebar.
- Show the 4 preloaded enterprise PDFs (`01_nexuscorp_overview_fy2025.pdf`, `02_hr_remote_work_and_benefits.pdf`, `03_project_orion_product_spec.pdf`, `04_information_security_policy.pdf`) with page counts, chunks, and `indexed` badges.
- Highlight **Tenant Isolation & Security**: *"Every PDF is validated for `%PDF` magic headers, partitioned by `user_id` inside both Gateway SQLite and ChromaDB/BM25, and sanitized against indirect prompt injection."*
- Click **"Ask PDF"** on `04_information_security_policy.pdf` to jump straight into a document-scoped workspace chat.

### Minute 1:45 – 3:00 | Hybrid RAG Streaming & Verifiable Page Citations
- Ask: **`What encryption standard, MFA rule, and SEV-1 MTTR target does NexusCorp enforce?`** (Mode: `Custom Hybrid RAG`, Retrieval: `Hybrid Dense + BM25 + RRF`).
- Watch the answer stream token-by-token (`SSE`) with a **"Document Grounded"** badge.
- Point out the right-hand **Response Inspector**:
  - Show exact citations (`04_information_security_policy.pdf`, Page 1 & Page 2), relevance scores, and exact source excerpts.
- Demonstrate **Hallucination Refusal**:
  - Ask: **`What is NexusCorp's submarine fleet budget?`**
  - Show the model explicitly refuses (`"I could not find the answer in the provided documents."`) with zero fabricated citations.

### Minute 3:00 – 4:15 | LangGraph Agent, Safe AST Calculator & Execution Trace
- Switch mode to **Agentic (LangGraph)** and set document scope to **All Documents**.
- Ask a math/tool prompt: **`Calculate 450000 * 0.28`** -> Returns **`126000`** immediately.
- Open the **Execution Trace** tab in the right inspector: show `analyze_query (tool_calc)` -> `execute_tools (calculate)` -> `generate_direct_answer` -> `validate_response`, latency, and zero retries—without exposing hidden chain-of-thought.
- Ask a sensitive action prompt: **`Export summary for document nexuscorp_report`** -> Watch the **Human Operator Authorization Required** banner pause the graph cleanly, then click **Approve & Execute** (or **Reject**) to demonstrate stateful checkpoint resumption.

### Minute 4:15 – 5:00 | Dual Pipeline (`LangChain RAG`) & Closing Architecture
- Click mode dropdown -> select **LangChain RAG** to show the parallel LCEL implementation sharing the exact same ChromaDB vector space.
- Open **System & Architecture** tab in the sidebar to display live Gateway health, active inference provider (`ollama` / `llama3.2:3b`), and multi-tier security guarantees.

---

## Part B: Resume & Portfolio Summary

### Resume Bullet Points (Concise)
> **Nexus AI — Enterprise Knowledge & Agentic AI Platform** *(React, TypeScript, Node.js/Express, Python/FastAPI, LangChain, LangGraph, ChromaDB)*
> - Architected a multi-tenant Enterprise RAG & Agentic AI platform with a React/TypeScript SaaS UI, Express authentication gateway, and FastAPI AI service running local Llama 3.2 3B and `nomic-embed-text`.
> - Engineered a from-scratch **Hybrid Search** engine combining dense ChromaDB cosine vectors and custom BM25Okapi via Reciprocal Rank Fusion (`RRF`), conversational query rewriting, and reranking alongside a parallel **LangChain LCEL** pipeline.
> - Built a stateful **LangGraph** workflow featuring dynamic intent routing, cyclic retrieval self-correction, AST-sandboxed math tools, Human-in-the-Loop approval gates, and durable WAL-mode SQLite checkpointing verified across OS process restarts.
> - Implemented end-to-end security including Scrypt/JWT auth, per-user document/conversation isolation, PDF magic-header validation, rate limiting, indirect prompt-injection framing, and >110 automated integration/unit tests.

### GitHub Repository Description
> Multi-tenant Enterprise Knowledge Assistant built with React + TypeScript, Node.js Express Gateway, Python FastAPI, ChromaDB + BM25 Hybrid RAG (RRF), LangChain LCEL, and Stateful LangGraph Agents with durable SQLite checkpoints, AST-safe tools, HITL approvals, and local/configurable LLM inference.

---

## Part C: Technical Interview Q&A

1. **Why combine Dense vector search with BM25 via Reciprocal Rank Fusion (RRF)?**
   *Answer:* Dense embeddings capture semantic meaning (synonyms/paraphrases) but blur rare technical identifiers, policy IDs (`SEC-POL-2024-V3`), and numbers (`$450,000`). BM25 excels at exact lexical matching. Since cosine distances and BM25 scores are on incompatible scales, RRF ($1 / (60 + \text{rank})$) fuses rank positions cleanly without fragile score calibration.
2. **How did you solve `AsyncSqliteSaver` event-loop errors in LangGraph?**
   *Answer:* `AsyncSqliteSaver` binds an internal `asyncio.Lock` to the active event loop. Sharing one global instance across FastAPI requests and pytest async loops throws `RuntimeError: Lock is bound to a different event loop`. We tied the production saver to FastAPI's `lifespan` (`app.state`) and isolated async callers via an event-loop-keyed registry (`_loop_agents`) sharing a WAL-mode SQLite file.
3. **How do you prevent indirect prompt injection from uploaded PDFs?**
   *Answer:* Retrieved chunks are sanitized to strip control chars and breakout tokens (`<|im_start|>`, `<system>`, `[INST]`), wrapped inside explicit `<untrusted_document_context>` delimiters, and paired with system prompt directives treating document text strictly as passive data rather than instructions.
4. **How do you enforce multi-tenant isolation across two databases?**
   *Answer:* Every uploaded PDF and conversation is owned by `user_id` in the Node.js Gateway SQLite database. The Gateway validates JWT identity and ownership *before* proxying to FastAPI, and passes `user_id` into ChromaDB `where` filters, BM25 filtering, delete checks, and namespaced LangGraph `thread_id`s (`userId:convId`).
5. **How did you secure the agent calculator and Human-in-the-Loop approvals?**
   *Answer:* The calculator walks Python's `ast.parse(..., mode="eval")` over an arithmetic whitelist—zero `eval()`/`exec()`—with caps on length (200 chars), AST nodes (50), depth (10), exponents ($\le 100$), and magnitude ($\le 10^{15}$). HITL checks state checkpoints so initial requests cannot pre-supply `approval_status="approved"`, and execution clears `pending_action` to block replay attacks.
