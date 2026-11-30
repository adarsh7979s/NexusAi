"""
Agent Nodes module.

Implements discrete, single-responsibility graph nodes for:
1. analyze_query_node: Intent classification and parameter extraction
2. retrieve_documents_node: Hybrid document retrieval
3. grade_retrieval_node: Retrieval sufficiency grading
4. rewrite_query_node: Query reformulation for retry
5. execute_tools_node: Safe execution of tools (calculator, metadata, export)
6. human_approval_node: Interruption gate for sensitive tool calls
7. generate_rag_answer_node: Grounded synthesis with citations
8. generate_direct_answer_node: Direct conversation or formatted tool output
9. validate_response_node: Final output validation and telemetry aggregation
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from ollama import AsyncClient

from app.agent_prompts import (
    AGENT_RAG_ANSWER_SYSTEM_PROMPT,
    DIRECT_ANSWER_SYSTEM_PROMPT,
    QUERY_ANALYSIS_SYSTEM_PROMPT,
    RETRIEVAL_GRADING_SYSTEM_PROMPT,
)
from app.agent_state import (
    AgentState,
    CitationRecord,
    DecisionRecord,
    PendingAction,
    RetrievedChunkRecord,
    ToolCallRecord,
)
from app.agent_tools import (
    calculate_tool,
    export_document_summary_tool,
    list_available_documents_tool,
    search_documents_tool,
    search_specific_document_tool,
)
from app.security_utils import sanitize_retrieved_chunk, wrap_untrusted_context
from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
from app.llm import generate_response
from app.query_rewriter import rewrite_query

logger = logging.getLogger(__name__)

# Heuristic patterns for instant, deterministic routing
_CALC_PATTERN = re.compile(r"^\s*(?:calculate|compute|what is)?\s*([0-9\.\,\$\s\+\-\*\/\(\)\^\%]+?)\s*\??\s*$", re.IGNORECASE)
_METADATA_PATTERN = re.compile(r"\b(list|show|what|available)\s+(all\s+)?(documents|files|pdfs|catalog)\b", re.IGNORECASE)
_EXPORT_PATTERN = re.compile(r"\b(export|archive)\s+(summary|document|report)\b", re.IGNORECASE)
_GREETING_PATTERN = re.compile(r"^\s*(hi|hello|hey|greetings|good morning|good afternoon|who are you|help|what can you do)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Node 1: Query Analysis
# ---------------------------------------------------------------------------

async def analyze_query_node(state: AgentState) -> Dict[str, Any]:
    """Analyze query intent, target document, and mathematical parameters."""
    query = state.get("query", "").strip()

    # Fast heuristics
    calc_match = _CALC_PATTERN.match(query)
    if calc_match and any(op in calc_match.group(1) for op in "+-*/^%"):
        decision: DecisionRecord = {
            "node": "analyze_query_node",
            "decision": "intent: tool_calc",
            "rationale": "Query contains an arithmetic mathematical expression",
        }
        return {
            "intent": "tool_calc",
            "calculation_expression": calc_match.group(1).strip(),
            "reasoning_decisions": [decision],
            "steps_taken": ["analyze_query (tool_calc)"],
            "execution_status": "analyzing",
        }

    if _METADATA_PATTERN.search(query):
        decision = {
            "node": "analyze_query_node",
            "decision": "intent: tool_metadata",
            "rationale": "User inquired about indexed documents or catalog listing",
        }
        return {
            "intent": "tool_metadata",
            "reasoning_decisions": [decision],
            "steps_taken": ["analyze_query (tool_metadata)"],
            "execution_status": "analyzing",
        }

    if _EXPORT_PATTERN.search(query):
        # Extract document target if present
        target = "nexuscorp_report"
        if "security" in query.lower():
            target = "security_policy"
        elif "product" in query.lower() or "spec" in query.lower():
            target = "product_spec"

        existing_pending = state.get("pending_action")
        existing_approval = state.get("approval_status")

        # Security check: Can only approve or reject if there is an existing pending action!
        # If no pending action was staged, approval cannot be pre-empted via API input on initial request.
        if existing_pending and existing_approval in {"approved", "rejected"}:
            status = existing_approval
            pending = existing_pending
        else:
            status = "pending"
            pending: PendingAction = {
                "action_type": "export_document_summary",
                "description": f"Export structured summary for document '{target}'",
                "parameters": {"document_id": target, "format": "markdown"},
            }

        decision = {
            "node": "analyze_query_node",
            "decision": f"intent: tool_sensitive (approval: {status})",
            "rationale": "User requested an export action requiring approval gate",
        }
        return {
            "intent": "tool_sensitive",
            "pending_action": pending,
            "approval_status": status,
            "reasoning_decisions": [decision],
            "steps_taken": [f"analyze_query (tool_sensitive - {status})"],
            "execution_status": "analyzing",
        }

    if _GREETING_PATTERN.match(query):
        decision = {
            "node": "analyze_query_node",
            "decision": "intent: direct",
            "rationale": "Conversational greeting or generic assistant inquiry",
        }
        return {
            "intent": "direct",
            "reasoning_decisions": [decision],
            "steps_taken": ["analyze_query (direct)"],
            "execution_status": "analyzing",
        }

    # Check for specific document mention
    lower_q = query.lower()
    target_doc = None
    if "security policy" in lower_q or "sec-pol" in lower_q:
        target_doc = "security_policy"
    elif "annual report" in lower_q or "financial report" in lower_q or "nexuscorp report" in lower_q:
        target_doc = "nexuscorp_report"
    elif "product spec" in lower_q or "eng-spec" in lower_q or "technical specification" in lower_q:
        target_doc = "product_spec"

    if target_doc:
        decision = {
            "node": "analyze_query_node",
            "decision": "intent: retrieve_specific",
            "rationale": f"Query targets specific document '{target_doc}'",
        }
        return {
            "intent": "retrieve_specific",
            "target_document": target_doc,
            "reasoning_decisions": [decision],
            "steps_taken": ["analyze_query (retrieve_specific)"],
            "execution_status": "analyzing",
        }

    # Default to comprehensive enterprise document retrieval
    decision = {
        "node": "analyze_query_node",
        "decision": "intent: retrieve_all",
        "rationale": "Enterprise domain question requiring hybrid document retrieval",
    }
    return {
        "intent": "retrieve_all",
        "reasoning_decisions": [decision],
        "steps_taken": ["analyze_query (retrieve_all)"],
        "execution_status": "analyzing",
    }


# ---------------------------------------------------------------------------
# Node 2: Document Retrieval
# ---------------------------------------------------------------------------

async def retrieve_documents_node(state: AgentState) -> Dict[str, Any]:
    """Retrieve document chunks using hybrid search."""
    query = state.get("rewritten_query") or state.get("query", "")
    intent = state.get("intent", "retrieve_all")
    target_doc = state.get("target_document")
    user_id = state.get("user_id")

    try:
        if intent == "retrieve_specific" and target_doc:
            search_res = await search_specific_document_tool(
                query=query, document_name_or_id=target_doc, top_k=5, user_id=user_id
            )
        else:
            search_res = await search_documents_tool(query=query, top_k=5, user_id=user_id)
        raw_results = search_res.get("results", [])
    except Exception as exc:
        logger.error("Document retrieval failed in retrieve_documents_node: %s", exc)
        raw_results = []

    chunks: List[RetrievedChunkRecord] = [
        {
            "chunk_id": r["chunk_id"],
            "content": r["content"],
            "document_name": r["document_name"],
            "page_numbers": r["page_numbers"],
            "relevance_score": r["relevance_score"],
        }
        for r in raw_results
    ]

    decision: DecisionRecord = {
        "node": "retrieve_documents_node",
        "decision": f"retrieved {len(chunks)} chunks",
        "rationale": f"Executed hybrid retrieval for query: '{query}'",
    }

    return {
        "retrieved_documents": chunks,
        "reasoning_decisions": [decision],
        "steps_taken": [f"retrieve_documents ({len(chunks)} chunks)"],
        "execution_status": "retrieving",
    }


# ---------------------------------------------------------------------------
# Node 3: Grade Retrieval
# ---------------------------------------------------------------------------

async def grade_retrieval_node(state: AgentState) -> Dict[str, Any]:
    """Assess whether retrieved documents contain sufficient information."""
    chunks = state.get("retrieved_documents", [])
    query = state.get("query", "")

    if not chunks:
        decision: DecisionRecord = {
            "node": "grade_retrieval_node",
            "decision": "grade: insufficient",
            "rationale": "No document chunks retrieved",
        }
        return {
            "retrieval_grade": "insufficient",
            "reasoning_decisions": [decision],
            "steps_taken": ["grade_retrieval (insufficient - 0 chunks)"],
            "execution_status": "grading",
        }

    # Evaluate relevance score threshold: if top chunk has high relevance, it is sufficient
    top_score = chunks[0]["relevance_score"]
    if top_score >= 0.70:
        grade = "sufficient"
        rationale = f"Top chunk relevance score is high ({top_score:.2f})"
    elif top_score >= 0.45:
        # Check keyword presence
        q_words = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 2]
        content_lower = " ".join(c["content"].lower() for c in chunks[:3])
        match_count = sum(1 for w in q_words if w in content_lower)
        if match_count >= max(1, len(q_words) // 2):
            grade = "sufficient"
            rationale = f"Retrieved chunks match majority of query terms ({match_count}/{len(q_words)})"
        else:
            grade = "insufficient"
            rationale = "Retrieved chunks lack sufficient query term overlap"
    else:
        grade = "insufficient"
        rationale = f"Top chunk relevance score is low ({top_score:.2f})"

    decision = {
        "node": "grade_retrieval_node",
        "decision": f"grade: {grade}",
        "rationale": rationale,
    }

    return {
        "retrieval_grade": grade,
        "reasoning_decisions": [decision],
        "steps_taken": [f"grade_retrieval ({grade})"],
        "execution_status": "grading",
    }


# ---------------------------------------------------------------------------
# Node 4: Query Rewrite (for retrieval retry)
# ---------------------------------------------------------------------------

async def rewrite_query_node(state: AgentState) -> Dict[str, Any]:
    """Reformulate query into alternative keywords and increment retry count."""
    current_retries = state.get("retry_count", 0)
    original_query = state.get("query", "")

    # Clean query into high-value keywords for BM25/Vector retrieval
    tokens = [w for w in re.findall(r"\w+", original_query) if len(w) > 2 and w.lower() not in {"what", "where", "when", "how", "who", "the", "and", "for"}]
    reformulated = " ".join(tokens) if tokens else original_query

    decision: DecisionRecord = {
        "node": "rewrite_query_node",
        "decision": f"reformulated to: '{reformulated}'",
        "rationale": f"Retrieval retry {current_retries + 1}",
    }

    return {
        "rewritten_query": reformulated,
        "retry_count": current_retries + 1,
        "reasoning_decisions": [decision],
        "steps_taken": [f"rewrite_query (retry {current_retries + 1})"],
        "execution_status": "rewriting",
    }


# ---------------------------------------------------------------------------
# Node 5: Tool Execution
# ---------------------------------------------------------------------------

async def execute_tools_node(state: AgentState) -> Dict[str, Any]:
    """Execute selected tool (Calculator, Metadata, or Approved Export)."""
    intent = state.get("intent", "")
    query = state.get("query", "")
    approval = state.get("approval_status", "")
    pending = state.get("pending_action")

    records: List[ToolCallRecord] = []

    if intent == "tool_calc":
        expr = state.get("calculation_expression") or query
        calc_res = calculate_tool(expr)
        records.append({
            "tool_name": "calculate",
            "args": {"expression": expr},
            "result": calc_res,
            "success": calc_res.get("success", False),
        })
        decision: DecisionRecord = {
            "node": "execute_tools_node",
            "decision": f"calculate result: {calc_res.get('result')}",
            "rationale": "Computed safe mathematical expression",
        }

    elif intent == "tool_metadata":
        meta_res = await list_available_documents_tool(user_id=state.get("user_id"))
        records.append({
            "tool_name": "list_available_documents",
            "args": {},
            "result": meta_res,
            "success": True,
        })
        decision = {
            "node": "execute_tools_node",
            "decision": f"listed {meta_res.get('total_documents')} documents",
            "rationale": "Retrieved document repository catalog",
        }

    elif intent == "tool_sensitive":
        if approval == "approved" and pending:
            doc_id = pending["parameters"].get("document_id", "nexuscorp_report")
            fmt = pending["parameters"].get("format", "markdown")
            export_res = export_document_summary_tool(
                document_id=doc_id,
                summary_format=fmt,
                user_id=state.get("user_id"),
            )
            records.append({
                "tool_name": "export_document_summary",
                "args": pending["parameters"],
                "result": export_res,
                "success": export_res.get("success", False),
            })
            decision = {
                "node": "execute_tools_node",
                "decision": f"executed export for {doc_id}",
                "rationale": "Approved sensitive action executed",
            }
            # Replay protection: Clear pending_action and mark approval_status as executed
            return {
                "tool_results": records,
                "pending_action": None,
                "approval_status": "executed",
                "reasoning_decisions": [decision],
                "steps_taken": [f"execute_tools ({[r['tool_name'] for r in records]})"],
                "execution_status": "tool_calling",
            }
        else:
            decision = {
                "node": "execute_tools_node",
                "decision": "action blocked or already executed",
                "rationale": "Sensitive action missing valid approval or was already executed",
            }
            records.append({
                "tool_name": "export_document_summary",
                "args": pending.get("parameters", {}) if pending else {},
                "result": {"error": "Action cannot be executed: No pending action or already executed."},
                "success": False,
            })
            return {
                "tool_results": records,
                "pending_action": None,
                "reasoning_decisions": [decision],
                "steps_taken": ["execute_tools (blocked)"],
                "execution_status": "tool_calling",
            }

    return {
        "tool_results": records,
        "reasoning_decisions": [decision],
        "steps_taken": [f"execute_tools ({[r['tool_name'] for r in records]})"],
        "execution_status": "tool_calling",
    }


# ---------------------------------------------------------------------------
# Node 6: Human Approval Gate
# ---------------------------------------------------------------------------

async def human_approval_node(state: AgentState) -> Dict[str, Any]:
    """Human-in-the-loop gate for sensitive actions."""
    status = state.get("approval_status", "pending")
    pending = state.get("pending_action")

    if status == "approved":
        if not pending:
            decision: DecisionRecord = {
                "node": "human_approval_node",
                "decision": "no pending action",
                "rationale": "Approval received but no pending action was staged or already executed",
            }
            return {
                "final_answer": "No pending action found to approve. The action may have already been executed.",
                "pending_action": None,
                "execution_status": "completed",
                "reasoning_decisions": [decision],
                "steps_taken": ["human_approval (no pending action)"],
            }
        decision: DecisionRecord = {
            "node": "human_approval_node",
            "decision": "proceed with action",
            "rationale": "Human approval was confirmed",
        }
        return {
            "execution_status": "approved",
            "reasoning_decisions": [decision],
            "steps_taken": ["human_approval (approved)"],
        }
    elif status == "rejected":
        decision = {
            "node": "human_approval_node",
            "decision": "abort action",
            "rationale": "Human operator rejected the action",
        }
        return {
            "final_answer": "The requested export action was rejected by human operator approval.",
            "pending_action": None,
            "approval_status": "rejected",
            "execution_status": "completed",
            "reasoning_decisions": [decision],
            "steps_taken": ["human_approval (rejected)"],
        }
    else:
        # Pending approval
        action_desc = pending.get("description", "Sensitive action") if pending else "Action"
        decision = {
            "node": "human_approval_node",
            "decision": "interrupt: pending human approval",
            "rationale": "Sensitive action requires human operator approval before execution",
        }
        return {
            "final_answer": f"APPROVAL REQUIRED: The agent proposed action '{action_desc}'. "
                           f"Please approve or reject this action to resume.",
            "execution_status": "interrupted_pending_approval",
            "reasoning_decisions": [decision],
            "steps_taken": ["human_approval (pending)"],
        }


# ---------------------------------------------------------------------------
# Node 7: Generate RAG Answer
# ---------------------------------------------------------------------------

async def generate_rag_answer_node(state: AgentState) -> Dict[str, Any]:
    """Generate grounded answer with citations from retrieved documents."""
    chunks = state.get("retrieved_documents", [])
    query = state.get("query", "")

    if not chunks:
        return {
            "final_answer": "I could not find any relevant information in the uploaded enterprise documents.",
            "citations": [],
            "execution_status": "completed",
            "steps_taken": ["generate_rag_answer (no chunks)"],
        }

    # Build context string
    sections = []
    citations: List[CitationRecord] = []
    seen = set()

    for i, c in enumerate(chunks, 1):
        pages_str = ", ".join(str(p) for p in c["page_numbers"])
        safe_content = sanitize_retrieved_chunk(c["content"])
        sections.append(
            f"[Source {i}] Document: {c['document_name']} | Pages: {pages_str}\n"
            f"{safe_content}"
        )
        key = (c["document_name"], tuple(c["page_numbers"]))
        if key not in seen:
            seen.add(key)
            citations.append({
                "document_name": c["document_name"],
                "page_numbers": c["page_numbers"],
                "chunk_preview": c["content"][:200] + ("..." if len(c["content"]) > 200 else ""),
                "relevance_score": c["relevance_score"],
            })

    context_block = wrap_untrusted_context("\n\n---\n\n".join(sections))
    user_prompt = f"CONTEXT:\n{context_block}\n\n---\n\nQUESTION: {query}"

    try:
        answer_text, _ = await generate_response(
            user_message=user_prompt,
            system_prompt=AGENT_RAG_ANSWER_SYSTEM_PROMPT,
        )
    except Exception as exc:
        logger.error("LLM inference failed in generate_rag_answer_node: %s", exc)
        answer_text = (
            "The AI inference service is temporarily unreachable to synthesize the final answer. "
            f"Retrieved {len(citations)} source document reference(s)."
        )

    decision: DecisionRecord = {
        "node": "generate_rag_answer_node",
        "decision": f"generated answer with {len(citations)} citations",
        "rationale": "Synthesized grounded answer from retrieved context",
    }

    return {
        "final_answer": answer_text,
        "citations": citations,
        "execution_status": "completed",
        "reasoning_decisions": [decision],
        "steps_taken": ["generate_rag_answer (completed)"],
    }


# ---------------------------------------------------------------------------
# Node 8: Generate Direct Answer
# ---------------------------------------------------------------------------

async def generate_direct_answer_node(state: AgentState) -> Dict[str, Any]:
    """Generate direct response for chit-chat, math calculations, or catalog info."""
    intent = state.get("intent", "direct")
    query = state.get("query", "")
    tool_results = state.get("tool_results", [])

    if intent == "tool_calc" and tool_results:
        res_data = tool_results[-1].get("result", {})
        if res_data.get("success"):
            val = res_data.get("result")
            answer = f"The calculation result for `{res_data.get('expression')}` is **{val}**."
        else:
            answer = f"Could not perform calculation: {res_data.get('error', 'Invalid expression')}."

    elif intent == "tool_metadata" and tool_results:
        meta_data = tool_results[-1].get("result", {})
        docs = meta_data.get("documents", [])
        if docs:
            doc_lines = [f"- **{d['document_name']}** (ID: `{d['document_id']}`, {d['chunk_count']} chunks, {d['total_pages']} pages)" for d in docs]
            answer = f"### Indexed Enterprise Documents ({len(docs)} total)\n\n" + "\n".join(doc_lines)
        else:
            answer = "There are currently no documents indexed in Nexus AI."

    else:
        try:
            answer, _ = await generate_response(
                user_message=query,
                system_prompt=DIRECT_ANSWER_SYSTEM_PROMPT,
            )
        except Exception as exc:
            logger.error("LLM inference failed in generate_direct_answer_node: %s", exc)
            answer = "The AI inference service is temporarily unreachable. Please check local Ollama status."

    decision: DecisionRecord = {
        "node": "generate_direct_answer_node",
        "decision": "direct answer generated",
        "rationale": f"Answered query under intent: {intent}",
    }

    return {
        "final_answer": answer,
        "citations": [],
        "execution_status": "completed",
        "reasoning_decisions": [decision],
        "steps_taken": ["generate_direct_answer (completed)"],
    }


# ---------------------------------------------------------------------------
# Node 9: Validate Response
# ---------------------------------------------------------------------------

async def validate_response_node(state: AgentState) -> Dict[str, Any]:
    """Perform final sanity checks and status confirmation."""
    answer = state.get("final_answer", "")
    citations = state.get("citations", [])
    status = state.get("execution_status", "completed")

    if not answer and status != "interrupted_pending_approval":
        answer = "I apologize, but I could not formulate a response. Please rephrase your question."

    return {
        "final_answer": answer,
        "execution_status": status if status == "interrupted_pending_approval" else "completed",
        "steps_taken": ["validate_response (verified)"],
    }
