"""
Agent Graph construction module.

Assembles the LangGraph StateGraph, defines conditional routing edges,
enforces retry limits, and attaches conversational checkpointer memory.
"""

from __future__ import annotations

import aiosqlite
import asyncio
import logging
import sqlite3
from typing import Any, Dict, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from app.config import AGENT_SQLITE_DB

from app.agent_nodes import (
    analyze_query_node,
    execute_tools_node,
    generate_direct_answer_node,
    generate_rag_answer_node,
    grade_retrieval_node,
    human_approval_node,
    retrieve_documents_node,
    rewrite_query_node,
    validate_response_node,
)
from app.agent_state import AgentState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Conditional Edge Routers
# ---------------------------------------------------------------------------

def route_after_query_analysis(
    state: AgentState,
) -> Literal["execute_tools", "human_approval", "retrieve_documents", "generate_direct_answer"]:
    """Route after query analysis based on classified intent."""
    intent = state.get("intent", "direct")
    approval = state.get("approval_status", "pending")
    pending = state.get("pending_action")

    if intent in {"tool_calc", "tool_metadata"}:
        return "execute_tools"
    if intent == "tool_sensitive":
        if approval == "approved" and pending:
            return "execute_tools"
        return "human_approval"
    if intent in {"retrieve_all", "retrieve_specific"}:
        return "retrieve_documents"
    return "generate_direct_answer"


def route_after_retrieval_grading(
    state: AgentState,
) -> Literal["generate_rag_answer", "rewrite_query"]:
    """Route after retrieval grading: proceed to answer or retry with rewrite."""
    grade = state.get("retrieval_grade", "sufficient")
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    if grade == "sufficient":
        return "generate_rag_answer"

    # If insufficient, check retry limit
    if retry_count < max_retries:
        return "rewrite_query"

    # Exhausted retries; formulate best-effort answer with available context
    return "generate_rag_answer"


def route_after_tools(
    state: AgentState,
) -> Literal["generate_direct_answer", "validate_response"]:
    """Route after tool execution: format answer or proceed to validation."""
    intent = state.get("intent", "")
    if intent in {"tool_calc", "tool_metadata"}:
        return "generate_direct_answer"
    return "validate_response"


def route_after_human_approval(
    state: AgentState,
) -> Literal["execute_tools", "validate_response"]:
    """Route after human approval check: execute tool if approved and pending, else finish."""
    status = state.get("approval_status", "pending")
    pending = state.get("pending_action")
    if status == "approved" and pending:
        return "execute_tools"
    return "validate_response"


# ---------------------------------------------------------------------------
# Durable SQLite Checkpointer Management
# ---------------------------------------------------------------------------

_loop_agents: dict[asyncio.AbstractEventLoop, tuple[Any, AsyncSqliteSaver]] = {}
_default_memory_checkpointer = MemorySaver()


async def init_agent_graph(
    db_path: str = AGENT_SQLITE_DB,
    checkpointer: Any | None = None,
) -> tuple[Any, AsyncSqliteSaver | Any]:
    """
    Initialize a compiled agent workflow with a durable AsyncSqliteSaver checkpointer.
    Returns (compiled_app, checkpointer).
    """
    if checkpointer is not None:
        compiled = build_agent_graph(checkpointer=checkpointer)
        return compiled, checkpointer

    conn = await aiosqlite.connect(db_path)
    await conn.execute("PRAGMA journal_mode=WAL;")
    await conn.execute("PRAGMA synchronous=NORMAL;")
    saver = AsyncSqliteSaver(conn)
    await saver.setup()
    compiled = build_agent_graph(checkpointer=saver)
    return compiled, saver


async def get_sqlite_checkpointer(db_path: str = AGENT_SQLITE_DB) -> AsyncSqliteSaver:
    """Convenience helper to retrieve an initialized AsyncSqliteSaver."""
    _, saver = await init_agent_graph(db_path=db_path)
    return saver


async def close_sqlite_checkpointer(saver: Any | None = None):
    """Cleanly close checkpointer connections."""
    global _loop_agents
    if saver is not None and hasattr(saver, "conn") and saver.conn:
        try:
            await saver.conn.close()
        except Exception:
            pass

    # Also clean up any loop-cached savers for the current running loop
    try:
        loop = asyncio.get_running_loop()
        if loop in _loop_agents:
            _, s = _loop_agents.pop(loop)
            if s and hasattr(s, "conn") and s.conn:
                try:
                    await s.conn.close()
                except Exception:
                    pass
    except RuntimeError:
        pass


def build_agent_graph(checkpointer: Any | None = None) -> Any:
    """
    Construct, wire, and compile the Nexus AI LangGraph agentic workflow.
    Defaults to memory checkpointer if none is supplied directly.
    """
    workflow = StateGraph(AgentState)

    # 1. Register Nodes
    workflow.add_node("analyze_query", analyze_query_node)
    workflow.add_node("retrieve_documents", retrieve_documents_node)
    workflow.add_node("grade_retrieval", grade_retrieval_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("execute_tools", execute_tools_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("generate_rag_answer", generate_rag_answer_node)
    workflow.add_node("generate_direct_answer", generate_direct_answer_node)
    workflow.add_node("validate_response", validate_response_node)

    # 2. Register Edges
    workflow.add_edge(START, "analyze_query")

    workflow.add_conditional_edges(
        "analyze_query",
        route_after_query_analysis,
        {
            "execute_tools": "execute_tools",
            "human_approval": "human_approval",
            "retrieve_documents": "retrieve_documents",
            "generate_direct_answer": "generate_direct_answer",
        },
    )

    workflow.add_edge("retrieve_documents", "grade_retrieval")

    workflow.add_conditional_edges(
        "grade_retrieval",
        route_after_retrieval_grading,
        {
            "generate_rag_answer": "generate_rag_answer",
            "rewrite_query": "rewrite_query",
        },
    )

    workflow.add_edge("rewrite_query", "retrieve_documents")

    workflow.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {
            "generate_direct_answer": "generate_direct_answer",
            "validate_response": "validate_response",
        },
    )

    workflow.add_conditional_edges(
        "human_approval",
        route_after_human_approval,
        {
            "execute_tools": "execute_tools",
            "validate_response": "validate_response",
        },
    )

    workflow.add_edge("generate_rag_answer", "validate_response")
    workflow.add_edge("generate_direct_answer", "validate_response")
    workflow.add_edge("validate_response", END)

    # Compile with specified or fallback memory checkpointer
    active_checkpointer = (
        checkpointer
        if checkpointer is not None
        else _default_memory_checkpointer
    )
    compiled_app = workflow.compile(checkpointer=active_checkpointer)
    return compiled_app


async def get_agent_app(
    force_reload: bool = False,
    checkpointer: Any | None = None,
    db_path: str | None = None,
) -> Any:
    """Return the active compiled agent application, backed by durable SQLite."""
    global _loop_agents
    loop = asyncio.get_running_loop()

    if not force_reload and checkpointer is None and loop in _loop_agents:
        app, saver = _loop_agents[loop]
        if saver and hasattr(saver, "conn") and getattr(saver.conn, "_running", False):
            return app

    # Prune closed loops
    dead = [l for l in _loop_agents if l.is_closed()]
    for dl in dead:
        _loop_agents.pop(dl, None)

    app, saver = await init_agent_graph(
        db_path=db_path or AGENT_SQLITE_DB,
        checkpointer=checkpointer,
    )
    _loop_agents[loop] = (app, saver)
    return app


async def run_agent(
    query: str,
    thread_id: str = "default",
    conversation_history: list[dict] | None = None,
    approval_status: str | None = None,
    max_retries: int = 2,
    custom_app: Any | None = None,
    user_id: str | None = None,
) -> AgentState:
    """
    Execute the agent workflow for a query within a specific thread session.
    """
    app = custom_app if custom_app is not None else await get_agent_app()
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: AgentState = {
        "query": query,
        "thread_id": thread_id,
        "user_id": user_id,
        "conversation_history": conversation_history or [],
        "retry_count": 0,
        "max_retries": max_retries,
        "steps_taken": [],
        "reasoning_decisions": [],
        "tool_results": [],
        "retrieved_documents": [],
        "citations": [],
        "execution_status": "analyzing",
    }

    if approval_status is not None:
        initial_state["approval_status"] = approval_status

    final_state = await app.ainvoke(initial_state, config=config)
    return final_state
