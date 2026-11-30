# Nexus AI — LangGraph & Agentic AI Architecture Guide

This guide explains the foundational principles, design patterns, and concrete implementation of **LangGraph and Agentic AI** in **Nexus AI (Phase 5)**.

Nexus AI has evolved from a linear, fixed-pipeline Retrieval-Augmented Generation (RAG) system into a **stateful, controllable, multi-step agentic workflow**. 

---

## 1. What is LangGraph?

Traditional LLM chains (including LangChain Expression Language / LCEL) are directed acyclic graphs (DAGs). They execute linearly: `Input -> Prompt -> Model -> Output Parser -> Output`.

However, real-world enterprise problem-solving is non-linear and requires:
1. **Cycles and Loops**: When retrieved information is inadequate, the system should rewrite the query and retry retrieval rather than hallucinating an answer.
2. **Dynamic Routing**: Depending on user intent, the system may need to perform math calculations, retrieve internal documentation, inspect database metadata, or ask for human confirmation.
3. **Controllable State**: Every intermediate reasoning decision, tool output, and document retrieval must be tracked in a persistent state structure.
4. **Human-in-the-Loop (HITL)**: High-stakes actions (such as exporting data or triggering external mutations) must pause for human operator approval before execution resumes.
5. **Session Checkpointing**: The agent must maintain conversation state across user interactions without requiring the caller to pass back the full intermediate graph state.

**LangGraph** is a framework developed by LangChain specifically designed to build stateful, multi-actor applications with LLMs through cyclic computational graphs.

```
+-----------------------------------------------------------------------------------+
|                                 Traditional LCEL                                  |
|   Prompt  -->  LLM  -->  Parser  -->  Retriever  -->  Prompt  -->  LLM  (Linear)  |
+-----------------------------------------------------------------------------------+

+-----------------------------------------------------------------------------------+
|                                     LangGraph                                     |
|                                                                                   |
|         +--------------+        [intent]         +----------------+               |
|         | QueryAnalysis| ----------------------> | Tool Execution |               |
|         +--------------+                         +----------------+               |
|                |                                                                  |
|                v [retrieve]                                                       |
|         +--------------+                         +----------------+               |
|   +---> | Document RAG |                         | Human Approval | <----+        |
|   |     +--------------+                         +----------------+      |        |
|   |            |                                                         |        |
|   |            v [grading]                                               |        |
|   |     +--------------+                                                 |        |
|   +---- | Query Rewrite| (Cycle up to max_retries)                       |        |
|         +--------------+                                                 |        |
|                |                                                         |        |
|                v [sufficient]                                            |        |
|         +--------------+                                                 |        |
|         | Answer Form  | ------------------------------------------------+        |
|         +--------------+                                                          |
+-----------------------------------------------------------------------------------+
```

---

## 2. Core Concepts: State, Nodes, Edges, and Checkpointers

A LangGraph application is structured around four fundamental primitives:

### A. State
The shared memory structure passed to and returned by every node in the graph. In Python, this is represented by a `typing.TypedDict` or Pydantic model. Each node receives the current state and returns a dictionary containing state updates.

### B. Nodes
Python functions (synchronous or asynchronous) that perform a discrete unit of work. A node takes `state: AgentState` as an argument, performs logic (such as calling Ollama, searching ChromaDB, or parsing ASTs), and returns updated keys.

### C. Edges
Connections that define execution transitions between nodes:
- **Direct Edges (`add_edge(source, target)`)**: Unconditional transitions (e.g., from `retrieve_documents` to `grade_retrieval`).
- **Conditional Edges (`add_conditional_edges(source, router_func, path_map)`)**: Dynamic transitions where a routing function inspects current state and determines which node to visit next.

### D. Checkpointer (`MemorySaver`)
A persistence mechanism that snapshots the entire `AgentState` after every node execution. By associating checkpoints with a `thread_id`, the agent can suspend execution (e.g., awaiting human approval) and resume seamlessly when the user returns.

---

## 3. State Management in Nexus AI (`app/agent_state.py`)

In Nexus AI, the state schema is strictly typed via `AgentState`:

```python
from typing import Any, Dict, List, Literal, Optional, TypedDict

class AgentState(TypedDict, total=False):
    # Session identity
    thread_id: str
    query: str
    conversation_history: List[Dict[str, str]]

    # Intent analysis
    intent: Literal[
        "direct",
        "retrieve_all",
        "retrieve_specific",
        "tool_calc",
        "tool_metadata",
        "tool_sensitive",
    ]
    target_document: Optional[str]
    rewritten_query: Optional[str]
    calculation_expression: Optional[str]

    # Retrieval and grading
    retrieved_documents: List[Dict[str, Any]]
    retrieval_grade: Literal["sufficient", "insufficient", "irrelevant"]
    retry_count: int
    max_retries: int

    # Tool execution
    tool_results: List[Dict[str, Any]]
    pending_action: Optional[Dict[str, Any]]
    approval_status: Literal["pending", "approved", "rejected"]

    # Decision audit trail & reasoning
    reasoning_decisions: List[Dict[str, str]]
    steps_taken: List[str]

    # Synthesis & output
    final_answer: str
    citations: List[Dict[str, Any]]
    execution_status: Literal["completed", "interrupted_pending_approval", "error"]
    error_message: Optional[str]
```

### State Design Principles:
1. **Schema Strictness**: LangGraph enforces that only keys declared in `AgentState` are persisted. Any undeclared key returned by a node is dropped.
2. **Cumulative Tracing**: Nodes append to `steps_taken` and `reasoning_decisions`, providing complete execution observability for every request.
3. **Safe Defaults**: `retry_count` starts at 0 with a hard `max_retries = 2` boundary to prevent infinite cyclic loops.

---

## 4. Graph Workflow & Node Architecture

Nexus AI uses **9 discrete, single-responsibility nodes**:

```mermaid
flowchart TD
    START([Start / User Query]) --> analyze[analyze_query_node]
    
    %% Intent Branching
    analyze -->|Direct Question| direct[generate_direct_answer_node]
    analyze -->|Tool Calc / Metadata| tools[execute_tools_node]
    analyze -->|Sensitive Action| approval_check{Human Approved?}
    analyze -->|Document Retrieval| retrieve[retrieve_documents_node]
    
    %% Approval Branching
    approval_check -->|No / Pending| human[human_approval_node]
    approval_check -->|Yes| tools
    human --> PAUSE([Interrupt / Await HITL])
    
    %% RAG Cycle
    retrieve --> grade[grade_retrieval_node]
    grade -->|Sufficient| rag_answer[generate_rag_answer_node]
    grade -->|Insufficient & Retries < 2| rewrite[rewrite_query_node]
    rewrite --> retrieve
    grade -->|Insufficient & Retries >= 2| rag_answer
    
    %% Final Validation
    direct --> validate[validate_response_node]
    tools --> validate
    rag_answer --> validate
    validate --> END_NODE([END / API Response])
```

### Node Responsibilities

| Node | File Location | Responsibility |
|---|---|---|
| `analyze_query_node` | `app/agent_nodes.py` | Classifies query into 6 intents: direct, retrieve_all, retrieve_specific, tool_calc, tool_metadata, or tool_sensitive. Extracts document filters and math expressions. |
| `retrieve_documents_node` | `app/agent_nodes.py` | Invokes hybrid dense+sparse retrieval with RRF ranking and optional cross-score reranking. |
| `grade_retrieval_node` | `app/agent_nodes.py` | Evaluates whether retrieved chunks contain sufficient factual ground truth to answer the query. |
| `rewrite_query_node` | `app/agent_nodes.py` | Expands abbreviations, eliminates conversational ambiguities, and re-frames query for better semantic/sparse keyword hits. |
| `execute_tools_node` | `app/agent_nodes.py` | Executes AST calculator, document listing tool, or approved sensitive document export. |
| `human_approval_node` | `app/agent_nodes.py` | Freezes graph execution, stages the pending mutation payload, and requests explicit user sign-off. |
| `generate_rag_answer_node` | `app/agent_nodes.py` | Synthesizes grounded answer using retrieved contexts with strict document citation markers. |
| `generate_direct_answer_node` | `app/agent_nodes.py` | Answers general conversational, reasoning, or programming questions without querying RAG vectors. |
| `validate_response_node` | `app/agent_nodes.py` | Final quality gate: checks answer coherence, formats structured source citations, and marks status as `completed`. |

---

## 5. Conditional Routing & Edge Logic

The graph utilizes four conditional routing functions in `app/agent_graph.py`:

### 1. `route_after_query_analysis(state)`
Directs the initial query along one of four paths:
```python
def route_after_query_analysis(state: AgentState) -> str:
    intent = state.get("intent", "direct")
    approval = state.get("approval_status", "pending")

    if intent in {"tool_calc", "tool_metadata"}:
        return "execute_tools"
    if intent == "tool_sensitive":
        if approval == "approved":
            return "execute_tools"
        return "human_approval"
    if intent in {"retrieve_all", "retrieve_specific"}:
        return "retrieve_documents"
    return "generate_direct_answer"
```

### 2. `route_after_retrieval_grading(state)`
Implements the **Cyclic Self-Correction Loop**:
```python
def route_after_retrieval_grading(state: AgentState) -> str:
    grade = state.get("retrieval_grade", "sufficient")
    retries = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    if grade == "sufficient" or retries >= max_retries:
        return "generate_rag_answer"
    return "rewrite_query"
```
- If the grading node determines context is `insufficient` and `retry_count < 2`, control loops back to `rewrite_query_node` -> `retrieve_documents_node`.
- If `retry_count >= 2`, the loop breaks to prevent infinite recursion, and `generate_rag_answer_node` produces an honest admission that the documents lack the requested information.

### 3. `route_after_human_approval(state)`
Controls execution depending on human approval status:
```python
def route_after_human_approval(state: AgentState) -> str:
    approval = state.get("approval_status", "pending")
    if approval == "approved":
        return "execute_tools"
    return END
```

---

## 6. Tool Calling Architecture & Security

Nexus AI provides four controlled agent tools defined in `app/agent_tools.py`.

### A. Document Retrieval Tools
1. `search_documents_tool(query, top_k, enable_reranking)`: Executes hybrid BM25 + dense retrieval across the entire knowledge repository.
2. `search_specific_document_tool(query, document_name, top_k)`: Restricts retrieval to chunks originating from a single target file.
3. `list_available_documents_tool()`: Queries ChromaDB metadata to return distinct indexed document filenames, chunk counts, and ingested dates.

### B. Safe Calculator Tool (Zero Arbitrary Code Execution)
Many enterprise systems naively invoke `eval()` or `exec()` for arithmetic, opening critical Remote Code Execution (RCE) vulnerabilities. 

Nexus AI evaluates arithmetic expressions exclusively using **Python Abstract Syntax Tree (AST)** inspection with a whitelist of permitted operator nodes:

```python
import ast
import operator

_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

def _eval_ast(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        return _SAFE_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        operand = _eval_ast(node.operand)
        return _SAFE_OPERATORS[type(node.op)](operand)
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")
```

Any attempt to execute functions (`os.system`), imports, comparisons, or attribute lookups (`__import__`) raises a strict `ValueError` and is rejected.

---

## 7. Human-in-the-Loop (HITL) Implementation

High-impact actions (such as exporting summarized documents, triggering external mutations, or deleting records) require human authorization.

```
Client Request                     Agent Engine                     Operator / UI
      |                                 |                                 |
      | 1. "Export summary for X"       |                                 |
      |-------------------------------->|                                 |
      |                                 | Classify: tool_sensitive        |
      |                                 | Approval: pending               |
      |                                 | Pause graph execution           |
      | 2. status="interrupted..."      |                                 |
      |<--------------------------------|                                 |
      |                                 |                                 |
      |                                 |====== [Human Review Prompt] ===>|
      |                                 |                                 |
      | 3. "Export summary for X"       |                                 |
      |    approval_status="approved"   |                                 |
      |-------------------------------->|                                 |
      |                                 | Checkpointer restores session   |
      |                                 | Route -> execute_tools_node     |
      |                                 | Generate export artifact        |
      | 4. status="completed"           |                                 |
      |<--------------------------------|                                 |
```

### HITL Lifecycle
1. **Trigger**: User requests an export (`"Export summary for document nexuscorp_report"`).
2. **Pause**: The agent detects `tool_sensitive` and `approval_status="pending"`. It stages the action in `pending_action`, sets `execution_status="interrupted_pending_approval"`, and terminates early at `END`.
3. **Interruption Response**:
   ```json
   {
     "status": "interrupted_pending_approval",
     "answer": "Sensitive operation requires human authorization: Export summary...",
     "pending_action": {
       "action": "export_document_summary",
       "document_name": "nexuscorp_report"
     }
   }
   ```
4. **Resumption**: The user or frontend resubmits the request to the same `conversation_id` with `"approval_status": "approved"`:
   ```json
   {
     "query": "Export summary for document nexuscorp_report",
     "conversation_id": "thread-123",
     "approval_status": "approved"
   }
   ```
5. **Execution**: The checkpointer loads the existing thread state, routes the execution to `execute_tools_node`, completes the export, and returns the final result.

---

## 8. Memory Management: Short-Term Context vs. Persistent State

Nexus AI separates conversational memory into two distinct tiers:

| Dimension | Short-Term Context (`conversation_history`) | Persistent Graph State (`AsyncSqliteSaver`) |
|---|---|---|
| **Storage Mechanism** | Ephemeral list in API payload / HTTP request | Durable SQLite checkpointer (`agent_checkpoints.db`) indexed by `thread_id` |
| **Scope** | Recent message turns (e.g. last 5 turns) | Full state dictionary (`AgentState`) |
| **Lifetime** | Lost if client refreshes without passing history | Survives application restarts, worker restarts, and OS reboots |
| **Contents** | User/Assistant text pairs | Retrieved documents, retry counters, pending actions, tool traces, decisions |
| **Concurrency & WAL** | Stateless per-turn HTTP processing | SQLite in Write-Ahead Logging (`WAL`) mode with event-loop-safe async connection management |
| **Use Case** | Query rewriting pronouns ("Where is *it* located?") | Pausing for human authorization, resuming interrupted multi-step workflows across sessions |

---

## 9. API Usage: `POST /agent/chat`

### Request Schema
```http
POST /agent/chat
Content-Type: application/json

{
  "query": "What was NexusCorp's Q3 revenue according to the financial report, and what is that divided by 3?",
  "conversation_id": "session-456",
  "conversation_history": []
}
```

### Response Schema
```json
{
  "answer": "According to the financial report, NexusCorp's Q3 revenue was $450,000. Dividing this by 3 yields 150,000.0.",
  "status": "completed",
  "conversation_id": "session-456",
  "steps": [
    "analyze_query",
    "retrieve_documents",
    "grade_retrieval",
    "generate_rag_answer",
    "validate_response"
  ],
  "tool_traces": [
    {
      "tool_name": "search_documents",
      "args": { "query": "NexusCorp Q3 revenue", "top_k": 3 },
      "result": { "matches_found": 3 },
      "success": true
    }
  ],
  "citations": [
    {
      "document_name": "nexuscorp_financials.pdf",
      "page_number": 2,
      "snippet": "In Q3 2024, NexusCorp generated revenue of $450,000..."
    }
  ],
  "pending_action": null,
  "model": "llama3.2:3b"
}
```

---

## 10. Summary of Architectural Advantages

By completing Phase 5 with LangGraph, Nexus AI achieves:
1. **Adaptive Query Execution**: Automatically distinguishes between pure reasoning, direct math, metadata inspection, and deep document retrieval.
2. **Self-Healing Retrieval**: Re-grades context relevance and automatically rewrites poorly formed queries before generation.
3. **Deterministic Safety**: Arithmetic is verified using strict AST walking; dangerous file mutations cannot happen without human authorization.
4. **Transparent Audit Trails**: Every response includes the complete list of graph nodes traversed and tools invoked.

---

## 11. Phase 5.1: Reliability, Security, and Persistence Hardening

Following an in-depth security and reliability audit in Phase 5.1, the agent architecture was hardened across four critical dimensions:

### A. Durable SQLite Checkpoint Persistence & Process Lifecycles
- **AsyncSqliteSaver Integration**: Conversation checkpoints are backed by `agent_checkpoints.db` using `AsyncSqliteSaver` in SQLite `WAL` mode. Checkpoints survive full application restarts, server crash recovery, and genuine OS process restarts without data loss.
- **FastAPI Lifespan Management**: Checkpointers are initialized during FastAPI's `@asynccontextmanager async def lifespan(app: FastAPI)` startup phase and bound to `app.state.agent_app`. On server shutdown, SQLite connections are drained and closed cleanly, preventing database file locks or leaked connections on Windows.
- **Event-Loop Isolation**: `AsyncSqliteSaver` maintains internal asyncio locks bound to specific event loops. Nexus AI caches compiled graphs in an event-loop-keyed registry (`_loop_agents`), guaranteeing that asynchronous testing fixtures (`pytest-asyncio`), background workers, and Starlette's `TestClient` never encounter `RuntimeError: Lock is bound to a different event loop`.
- **Thread Isolation**: Checkpoints strictly isolate states by `thread_id` (or `conversation_id`), preventing state contamination across distinct users or concurrent conversations.

### B. Calculator Security & AST Resource Boundaries
The AST-evaluated calculator was hardened with strict defensive boundaries to prevent Denial of Service (DoS) and resource exhaustion attacks without using `eval()` or `exec()`:

| Constraint | Limit | Defense Rationale |
|---|---|---|
| **Max Expression Length** | 200 characters | Prevents memory allocation abuse and giant strings |
| **Max AST Nodes** | 50 nodes | Caps complexity of compound arithmetic expressions |
| **Max AST Depth** | 10 levels | Prevents stack overflow and parser exhaustion |
| **Max Exponent Size** | 100 (`a ** b`) | Blocks CPU-pegging massive integer calculations (e.g. `2 ** 1000000`) |
| **Max Numeric Magnitude** | $1 \times 10^{15}$ | Rejects excessively large numbers that degrade CPU arithmetic performance |
| **Division / Modulo by Zero** | Blocked | Catches `ZeroDivisionError` in `/`, `//`, and `%` operations |
| **Complex Numbers** | Blocked | Rejects fractional powers of negative numbers (e.g. `(-4) ** 0.5`) |
| **Boolean Constants** | Blocked | Rejects `True` and `False` as operands |
| **NaN / Infinity** | Blocked | Filters invalid floating-point results |
| **Operator Whitelist** | `+`, `-`, `*`, `/`, `//`, `%`, `**`, unary `+`, `-` | All bitwise (`<<`, `>>`, `&`, `\|`, `~`), comparison, and boolean logic operators rejected |

### C. Human-in-the-Loop Security & Lifecycle Integrity
- **Initial Request Bypass Protection**: In `analyze_query_node`, if an incoming request provides `approval_status="approved"` without an already-staged `pending_action` in the conversation state, approval is ignored and forced to `pending`. Actions can never be pre-authorized or bypassed via API input manipulation.
- **Replay Protection**: When an approved sensitive action executes in `execute_tools_node`, the state clears `pending_action = None` and records `approval_status = "executed"`. Subsequent requests to the same thread cannot re-execute the action without going through a fresh staging and human confirmation cycle.
- **Rejection Clearing**: If an operator rejects an action, `pending_action` is cleared, `approval_status` is set to `"rejected"`, and the workflow cleanly completes without mutating resources.
- **Cross-Conversation Isolation**: Approving in conversation A has zero effect on pending actions in conversation B.

### D. Observability & Privacy Protection
- **Performance & Retry Metrics**: The `/agent/chat` endpoint records and returns `duration_ms` (end-to-end execution latency in milliseconds) and `retry_count` (number of query rewrites triggered by retrieval grading).
- **Execution Tracing**: Traces document the nodes visited, tools called, input arguments, execution success status, and citations.
- **Information Privacy**: Internal chain-of-thought tokens, raw system prompts, document database secrets, and checkpointer connection parameters are strictly excluded from response payloads.
