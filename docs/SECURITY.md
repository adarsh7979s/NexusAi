# Nexus AI — Security Architecture & Controls

## 1. Authentication & Session Handling
- **Password Hashing:** `backend/nodejs/src/auth.ts` uses Node.js `crypto.scryptSync` with a cryptographically random 16-byte salt per user (`salt:hash`) and constant-time comparison (`crypto.timingSafeEqual`).
- **JWT Tokens:** Signed with `HS256` using `JWT_SECRET` (validated to be $\ge 16$ characters; gateway fails startup in `NODE_ENV=production` if `JWT_SECRET` is missing). No hardcoded static passwords or secrets exist in source code.
- **Internal Service Authentication:** Communication between the Node.js Gateway and FastAPI AI Service validates a shared secret header `X-Internal-API-Key` using constant-time `hmac.compare_digest` whenever `NEXUS_INTERNAL_API_KEY` is set. Internal ports (`8000`, `4000`) are not bound publicly in `docker-compose.yml`.

## 2. Multi-Tenant User Isolation
- **Documents:** Every uploaded PDF is stored in Gateway SQLite tied to `user_id` AND indexed into ChromaDB and BM25 with `metadata.user_id`. Queries, listings, document-scoped filtering, and deletion verify `user_id` ownership in BOTH the Gateway and AI Service.
- **Conversations & Checkpoints:** Gateway verifies `conversation.user_id === req.user.id` before reading, clearing, deleting, or querying a conversation. LangGraph thread IDs are strictly namespaced as `${userId}:${conversationId}`.

## 3. File Upload & Input Validation
- **Extension & MIME checks:** Only `.pdf` files accepted.
- **PDF Magic Header Validation:** Both Gateway (`multer` memory buffer) and FastAPI inspect leading bytes for `%PDF` to reject renamed HTML/scripts/executables.
- **Size Limits:** Strict 50 MB upload cap (`MAX_UPLOAD_SIZE_BYTES`) and schema validation (`zod` on Gateway, `pydantic` on FastAPI).
- **Path Traversal Prevention:** `sanitize_filename` strips directory separators (`../`) via `Path(filename).name` and character allowlists.

## 4. Indirect Prompt-Injection Defense
- Retrieved document text is treated strictly as **untrusted data**, never instructions.
- `sanitize_retrieved_chunk` (`ai-service/app/security_utils.py`) removes control characters and neutralizes delimiter/instruction breakout markers (`<|im_start|>`, `<system>`, `[INST]`).
- Context passages are wrapped in `<untrusted_document_context>...</untrusted_document_context>` fences, paired with explicit system-prompt instructions to ignore embedded commands.

## 5. Safe Tool & Agent Execution
- **AST Calculator (`app/agent_tools.py`):** Zero `eval()`/`exec()`. Strict caps: 200 chars, 50 AST nodes, depth 10, exponent $\le 100$, magnitude $\le 10^{15}$, division/modulo-by-zero checks, complex number & boolean rejection.
- **Human-in-the-Loop (HITL):**
  - Initial-request bypass prevented (`analyze_query_node` ignores `approval_status="approved"` unless `pending_action` is already staged in the thread checkpoint).
  - Replay attacks prevented (`execute_tools_node` sets `pending_action = None` and marks `approval_status = "executed"`).

## 6. Network, Rate Limiting & Privacy Controls
- **HTTP Headers & CORS:** `helmet` middleware on Gateway; explicit `CORS_ORIGIN` allowlists on both Gateway and FastAPI.
- **Rate Limiting:** `express-rate-limit` caps authentication attempts (`40 req / 15 min`), chat requests (`30 req / min`), and general API traffic (`180 req / min`).
- **Telemetry Privacy:** Internal stack traces, filesystem paths, API keys, raw system prompts, and full uploaded document contents are omitted from client responses and error handlers.
