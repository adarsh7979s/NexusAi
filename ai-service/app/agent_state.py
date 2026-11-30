"""
Agent State module for LangGraph workflows.

Defines the typed dictionary tracking the state of the agent as it transitions
through query analysis, tool execution, retrieval, grading, rewrites, and generation.
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict
import operator


def append_list(existing: list, new_items: list) -> list:
    """Reducer helper to append new items to an existing list."""
    if not existing:
        return list(new_items)
    return existing + list(new_items)


class ToolCallRecord(TypedDict):
    """Record of an executed tool call."""
    tool_name: str
    args: Dict[str, Any]
    result: Any
    success: bool


class RetrievedChunkRecord(TypedDict):
    """Record of a retrieved chunk inside the graph state."""
    chunk_id: str
    content: str
    document_name: str
    page_numbers: List[int]
    relevance_score: float


class CitationRecord(TypedDict):
    """Citation record accompanying an agent response."""
    document_name: str
    page_numbers: List[int]
    chunk_preview: str
    relevance_score: float


class DecisionRecord(TypedDict):
    """Record of a reasoning decision made at a graph node."""
    node: str
    decision: str
    rationale: str


class PendingAction(TypedDict):
    """Action requiring human-in-the-loop approval before execution."""
    action_type: str
    description: str
    parameters: Dict[str, Any]


class AgentState(TypedDict, total=False):
    """
    Typed graph state for Nexus AI agent workflows.
    Tracks query, conversation context, intermediate reasoning, tool calls,
    retrieval results, and response lifecycle.
    """
    # 1. Inputs & Identity
    query: str
    thread_id: str
    user_id: Optional[str]
    conversation_history: List[Dict[str, str]]

    # 2. Intent & Routing
    intent: str  # "direct", "retrieve_all", "retrieve_specific", "tool_calc", "tool_metadata", "tool_sensitive"
    target_document: Optional[str]
    rewritten_query: Optional[str]
    calculation_expression: Optional[str]

    # 3. Retrieval & Grading
    retrieved_documents: List[RetrievedChunkRecord]
    retrieval_grade: str  # "sufficient" or "insufficient"
    retry_count: int
    max_retries: int

    # 4. Tools & Actions
    tool_results: Annotated[List[ToolCallRecord], append_list]
    pending_action: Optional[PendingAction]
    approval_status: Optional[str]  # "pending", "approved", "rejected"

    # 5. Reasoning & Observability
    reasoning_decisions: Annotated[List[DecisionRecord], append_list]
    steps_taken: Annotated[List[str], append_list]

    # 6. Outputs
    final_answer: str
    citations: List[CitationRecord]
    execution_status: str  # "analyzing", "retrieving", "tool_calling", "generating", "completed", "interrupted_pending_approval", "error"
    error_message: Optional[str]
