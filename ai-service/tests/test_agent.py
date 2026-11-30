"""
Unit and integration tests for Phase 5: LangGraph and Agentic AI.
"""

import aiosqlite
import asyncio
import os
import sqlite3
import tempfile
import uuid
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.main import app
from app.agent_tools import (
    calculate_tool,
    list_available_documents_tool,
    search_documents_tool,
    search_specific_document_tool,
    export_document_summary_tool,
    MAX_EXPRESSION_LENGTH,
    MAX_AST_NODES,
    MAX_AST_DEPTH,
    MAX_EXPONENT_VALUE,
    MAX_NUMERIC_MAGNITUDE,
)
from app.agent_graph import (
    build_agent_graph,
    run_agent,
    route_after_query_analysis,
    route_after_retrieval_grading,
    route_after_human_approval,
    get_sqlite_checkpointer,
    close_sqlite_checkpointer,
)
from app.agent_state import AgentState
from app.agent_nodes import (
    analyze_query_node,
    grade_retrieval_node,
    rewrite_query_node,
)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. Tools Tests
# ---------------------------------------------------------------------------

class TestAgentTools:
    """Tests for discrete, typed agent tools."""

    def test_calculator_valid_operations(self):
        # Addition, subtraction, multiplication, division, precedence
        assert calculate_tool("450 + 50")["result"] == 500
        assert calculate_tool("450 - 65")["result"] == 385
        assert calculate_tool("450 * 0.28")["result"] == 126.0
        assert calculate_tool("180 / 12")["result"] == 15
        assert calculate_tool("(450 - 65) * 1.15")["result"] == 442.75

    def test_calculator_natural_language_stripping(self):
        # Handles leading 'What is', 'Calculate', $, commas, and trailing ?
        r1 = calculate_tool("What is $450,000 * 0.28?")
        assert r1["success"] is True
        assert r1["result"] == 126000.0

        r2 = calculate_tool("calculate 180 / 12?")
        assert r2["success"] is True
        assert r2["result"] == 15

    def test_calculator_security_ast_rejection(self):
        # Disallow arbitrary code execution, functions, imports, variable names
        r1 = calculate_tool("__import__('os').system('dir')")
        assert r1["success"] is False
        assert "Invalid calculation" in r1["error"]

        r2 = calculate_tool("open('/etc/passwd')")
        assert r2["success"] is False

        r3 = calculate_tool("exec('x = 10')")
        assert r3["success"] is False

    @pytest.mark.asyncio
    async def test_list_available_documents_tool(self):
        res = await list_available_documents_tool()
        assert "total_documents" in res
        assert "documents" in res
        assert isinstance(res["documents"], list)

    @pytest.mark.asyncio
    async def test_search_documents_tool(self):
        with patch("app.agent_tools.rag_search") as mock_search:
            from app.vector_store import SearchResult
            mock_search.return_value = [
                SearchResult(
                    chunk_id="c1",
                    content="Project Orion details",
                    document_name="spec.pdf",
                    page_numbers=[1],
                    distance=0.1,
                )
            ]
            res = await search_documents_tool("Project Orion", top_k=1)
            assert res["count"] == 1
            assert res["results"][0]["chunk_id"] == "c1"
            assert res["results"][0]["relevance_score"] == 0.9

    @pytest.mark.asyncio
    async def test_search_specific_document_tool(self):
        with patch("app.vector_store.list_documents") as mock_list, \
             patch("app.agent_tools.rag_search") as mock_search:
            from app.vector_store import DocumentInfo, SearchResult
            mock_list.return_value = [
                DocumentInfo(document_id="sec_doc", document_name="security.pdf", chunk_count=2, total_pages=1)
            ]
            mock_search.return_value = [
                SearchResult(
                    chunk_id="s1",
                    content="AES-256 policy",
                    document_name="security.pdf",
                    page_numbers=[1],
                    distance=0.2,
                )
            ]
            res = await search_specific_document_tool("AES", document_name_or_id="security.pdf", top_k=1)
            assert res["count"] == 1
            assert res["document_id"] == "sec_doc"

    def test_export_document_summary_tool(self):
        with patch("app.vector_store.list_documents") as mock_list:
            from app.vector_store import DocumentInfo
            mock_list.return_value = [
                DocumentInfo(document_id="doc1", document_name="test.pdf", chunk_count=1, total_pages=1)
            ]
            res = export_document_summary_tool("doc1", summary_format="markdown")
            assert res["success"] is True
            assert res["action"] == "export_document_summary"
            assert res["document_name"] == "test.pdf"


# ---------------------------------------------------------------------------
# 2. Nodes & Routing Tests
# ---------------------------------------------------------------------------

class TestAgentNodesAndRouting:
    """Tests for discrete graph node logic and conditional edge routing."""

    @pytest.mark.asyncio
    async def test_analyze_query_node_heuristics(self):
        # Calc
        s_calc = await analyze_query_node({"query": "What is 450 * 0.28?"})
        assert s_calc["intent"] == "tool_calc"
        assert route_after_query_analysis(s_calc) == "execute_tools"

        # Metadata
        s_meta = await analyze_query_node({"query": "List all available documents"})
        assert s_meta["intent"] == "tool_metadata"
        assert route_after_query_analysis(s_meta) == "execute_tools"

        # Direct
        s_dir = await analyze_query_node({"query": "Hello there!"})
        assert s_dir["intent"] == "direct"
        assert route_after_query_analysis(s_dir) == "generate_direct_answer"

        # Sensitive Action
        s_sens = await analyze_query_node({"query": "Export summary for document report"})
        assert s_sens["intent"] == "tool_sensitive"
        assert route_after_query_analysis(s_sens) == "human_approval"

        # Target specific doc
        s_spec = await analyze_query_node({"query": "What does the security policy say?"})
        assert s_spec["intent"] == "retrieve_specific"
        assert route_after_query_analysis(s_spec) == "retrieve_documents"

    @pytest.mark.asyncio
    async def test_grade_retrieval_node_sufficient(self):
        state = {
            "query": "What is the revenue?",
            "retrieved_documents": [
                {
                    "chunk_id": "c1",
                    "content": "Revenue was $450 million in FY2024.",
                    "document_name": "report.pdf",
                    "page_numbers": [1],
                    "relevance_score": 0.85,
                }
            ],
        }
        res = await grade_retrieval_node(state)
        assert res["retrieval_grade"] == "sufficient"
        state["retrieval_grade"] = "sufficient"
        assert route_after_retrieval_grading(state) == "generate_rag_answer"

    @pytest.mark.asyncio
    async def test_grade_retrieval_node_insufficient_and_retry(self):
        state = {
            "query": "What is the cryptocurrency policy?",
            "retrieved_documents": [
                {
                    "chunk_id": "c1",
                    "content": "Employee benefits include health insurance.",
                    "document_name": "hr.pdf",
                    "page_numbers": [1],
                    "relevance_score": 0.20,
                }
            ],
            "retry_count": 0,
            "max_retries": 2,
        }
        res = await grade_retrieval_node(state)
        assert res["retrieval_grade"] == "insufficient"
        state["retrieval_grade"] = "insufficient"
        assert route_after_retrieval_grading(state) == "rewrite_query"

    @pytest.mark.asyncio
    async def test_retry_limit_exhaustion(self):
        state = {
            "retrieval_grade": "insufficient",
            "retry_count": 2,
            "max_retries": 2,
        }
        # Exhausted retries routes to generate_rag_answer to gracefully state missing info
        assert route_after_retrieval_grading(state) == "generate_rag_answer"

    @pytest.mark.asyncio
    async def test_rewrite_query_node(self):
        state = {
            "query": "What is the policy for encryption in transit?",
            "retry_count": 0,
        }
        res = await rewrite_query_node(state)
        assert res["retry_count"] == 1
        assert "policy" in res["rewritten_query"]
        assert "encryption" in res["rewritten_query"]


# ---------------------------------------------------------------------------
# 3. Workflow & Human-in-the-Loop Tests
# ---------------------------------------------------------------------------

class TestAgentWorkflowAndApproval:
    """Tests for complete workflow execution, approval interrupt, and checkpointer."""

    def test_graph_construction(self):
        graph = build_agent_graph()
        assert graph is not None

    @pytest.mark.asyncio
    async def test_agent_calculator_execution(self):
        res = await run_agent("What is 180 / 12?", thread_id="t_calc_test")
        assert res["execution_status"] == "completed"
        assert "15" in res["final_answer"]
        assert any(t["tool_name"] == "calculate" for t in res["tool_results"])

    @pytest.mark.asyncio
    async def test_agent_human_in_the_loop_approval_flow(self):
        thread = "t_approval_unit_test"

        # 1. Trigger sensitive action -> Expect interrupt / pending approval
        state_1 = await run_agent("Export summary for document security_policy", thread_id=thread)
        assert state_1["execution_status"] == "interrupted_pending_approval"
        assert state_1["pending_action"] is not None
        assert state_1["pending_action"]["action_type"] == "export_document_summary"
        assert "APPROVAL REQUIRED" in state_1["final_answer"]

        # 2. Reject action
        state_reject = await run_agent(
            "Export summary for document security_policy",
            thread_id=thread,
            approval_status="rejected",
        )
        assert state_reject["execution_status"] == "completed"
        assert "rejected" in state_reject["final_answer"].lower()

        # 3. Approve action on separate thread
        thread_app = "t_approval_unit_test_approve"
        s1 = await run_agent("Export summary for document security_policy", thread_id=thread_app)
        assert s1["execution_status"] == "interrupted_pending_approval"
        state_approve = await run_agent(
            "Export summary for document security_policy",
            thread_id=thread_app,
            approval_status="approved",
        )
        assert state_approve["execution_status"] == "completed"
        assert any(t["tool_name"] == "export_document_summary" for t in state_approve["tool_results"])
        assert any(t["success"] is True for t in state_approve["tool_results"])

    @pytest.mark.asyncio
    async def test_agent_session_memory_persistence(self):
        thread = "t_memory_session_test"

        # First turn
        r1 = await run_agent("What is 100 + 50?", thread_id=thread)
        assert "150" in r1["final_answer"]

        # Second turn on same thread
        r2 = await run_agent("What is 200 + 300?", thread_id=thread)
        assert "500" in r2["final_answer"]
        assert r2["thread_id"] == thread


# ---------------------------------------------------------------------------
# 4. API Endpoint Integration Tests
# ---------------------------------------------------------------------------

class TestAgentChatEndpoint:
    """Integration tests for POST /agent/chat."""

    def test_agent_chat_calc_endpoint(self, client):
        payload = {
            "query": "What is 450 * 0.28?",
            "conversation_id": "api_calc_test",
        }
        resp = client.post("/agent/chat", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert "126" in data["answer"]
        assert len(data["tool_traces"]) >= 1
        assert data["tool_traces"][0]["tool_name"] == "calculate"

    def test_agent_chat_metadata_endpoint(self, client):
        payload = {
            "query": "List all available documents",
            "conversation_id": "api_meta_test",
        }
        resp = client.post("/agent/chat", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert "Indexed Enterprise Documents" in data["answer"]
        assert any(t["tool_name"] == "list_available_documents" for t in data["tool_traces"])

    def test_agent_chat_approval_lifecycle_endpoint(self, client):
        thread = "api_approval_lifecycle"

        # Step 1: Trigger sensitive export
        p1 = {"query": "Export summary for document nexuscorp_report", "conversation_id": thread}
        resp1 = client.post("/agent/chat", json=p1)
        assert resp1.status_code == 200
        d1 = resp1.json()
        assert d1["status"] == "interrupted_pending_approval"
        assert d1["pending_action"] is not None

        # Step 2: Resume with approval
        p2 = {
            "query": "Export summary for document nexuscorp_report",
            "conversation_id": thread,
            "approval_status": "approved",
        }
        resp2 = client.post("/agent/chat", json=p2)
        assert resp2.status_code == 200
        d2 = resp2.json()
        assert d2["status"] == "completed"
        assert any(t["tool_name"] == "export_document_summary" for t in d2["tool_traces"])
        assert d2["duration_ms"] > 0
        assert d2["retry_count"] >= 0


# ---------------------------------------------------------------------------
# 5. Phase 5.1: Calculator Security & Adversarial Audits
# ---------------------------------------------------------------------------

class TestCalculatorAdversarialAndLimits:
    """Security and adversarial tests for AST-evaluated calculator."""

    def test_division_and_modulo_by_zero(self):
        r1 = calculate_tool("10 / 0")
        assert r1["success"] is False
        assert "Division by zero" in r1["error"]

        r2 = calculate_tool("10 // 0")
        assert r2["success"] is False
        assert "Division by zero" in r2["error"]

        r3 = calculate_tool("10 % 0")
        assert r3["success"] is False
        assert "Modulo by zero" in r3["error"]

    def test_exponent_size_limit(self):
        # Exponent exceeding MAX_EXPONENT_VALUE (100)
        res = calculate_tool("2 ** 105")
        assert res["success"] is False
        assert "Exponent exceeds maximum safe limit" in res["error"]

    def test_negative_base_fractional_exponent_complex(self):
        res = calculate_tool("(-4) ** 0.5")
        assert res["success"] is False
        assert "complex numbers" in res["error"].lower()

    def test_numeric_magnitude_limit(self):
        # Numeric literal exceeding MAX_NUMERIC_MAGNITUDE (1e15)
        res = calculate_tool("10000000000000000 + 1")
        assert res["success"] is False
        assert "magnitude" in res["error"].lower()

    def test_deeply_nested_expressions_depth_limit(self):
        # Nesting depth > 10
        deep = "(((((((((((1 + 1)))))))))))"
        res = calculate_tool(deep)
        assert res["success"] is False
        assert "maximum nesting depth" in res["error"]

    def test_expression_character_length_limit(self):
        # Length > 200 chars
        long_expr = "1 + " * 60 + "1"  # 241 chars
        res = calculate_tool(long_expr)
        assert res["success"] is False
        assert "exceeds limit" in res["error"]

    def test_ast_node_count_complexity_limit(self):
        # Many nodes within 200 chars
        many_nodes = " + ".join(["1"] * 26)  # 26 additions + constants = 52 nodes > 50
        res = calculate_tool(many_nodes)
        assert res["success"] is False
        assert "AST nodes" in res["error"]

    def test_unsupported_operators_rejected(self):
        # Bitwise, shift, comparison, boolean
        assert calculate_tool("10 << 2")["success"] is False
        assert calculate_tool("10 >> 1")["success"] is False
        assert calculate_tool("10 & 2")["success"] is False
        assert calculate_tool("10 | 2")["success"] is False
        assert calculate_tool("~10")["success"] is False
        assert calculate_tool("10 == 10")["success"] is False
        assert calculate_tool("10 < 20")["success"] is False

    def test_arbitrary_code_injection_rejected(self):
        assert calculate_tool("__import__('os').system('dir')")["success"] is False
        assert calculate_tool("eval('1 + 1')")["success"] is False
        assert calculate_tool("open('README.md')")["success"] is False
        assert calculate_tool("print(123)")["success"] is False

    def test_boolean_constants_rejected(self):
        assert calculate_tool("True + 1")["success"] is False
        assert calculate_tool("False * 10")["success"] is False

    def test_syntax_errors_and_malformed_inputs(self):
        assert calculate_tool("10 +* 5")["success"] is False
        assert calculate_tool("()")["success"] is False
        assert calculate_tool("[1, 2, 3]")["success"] is False
        assert calculate_tool("{'a': 1}")["success"] is False
        assert calculate_tool("")["success"] is False


# ---------------------------------------------------------------------------
# 6. Phase 5.1: Human-in-the-Loop Security & Lifecycle Audits
# ---------------------------------------------------------------------------

class TestHumanInTheLoopSecurity:
    """Security tests for Human-in-the-Loop approval and resume mechanisms."""

    def test_approval_cannot_be_bypassed_on_initial_request(self, client):
        # An attacker sends approval_status="approved" on their FIRST request
        # The agent must NOT execute the action; it must stage it and pause for approval.
        thread = f"hitl_bypass_{uuid.uuid4().hex[:8]}"
        payload = {
            "query": "Export summary for document nexuscorp_report",
            "conversation_id": thread,
            "approval_status": "approved",
        }
        resp = client.post("/agent/chat", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "interrupted_pending_approval"
        assert data["pending_action"] is not None
        assert not any(t["tool_name"] == "export_document_summary" for t in data["tool_traces"])

    def test_replay_protection_repeated_approval_does_not_execute_twice(self, client):
        thread = f"hitl_replay_{uuid.uuid4().hex[:8]}"

        # Turn 1: Staged
        p1 = {"query": "Export summary for document nexuscorp_report", "conversation_id": thread}
        r1 = client.post("/agent/chat", json=p1).json()
        assert r1["status"] == "interrupted_pending_approval"

        # Turn 2: Approve -> Executed
        p2 = {"query": "Export summary for document nexuscorp_report", "conversation_id": thread, "approval_status": "approved"}
        r2 = client.post("/agent/chat", json=p2).json()
        assert r2["status"] == "completed"
        assert any(t["tool_name"] == "export_document_summary" for t in r2["tool_traces"])

        # Turn 3: Replay attack (re-sending approval to execute again)
        p3 = {"query": "Export summary for document nexuscorp_report", "conversation_id": thread, "approval_status": "approved"}
        r3 = client.post("/agent/chat", json=p3).json()
        # Action must NOT be executed a second time!
        # Exactly 1 execution trace from Turn 2 must exist, none added in Turn 3
        export_traces = [t for t in r3["tool_traces"] if t["tool_name"] == "export_document_summary"]
        assert len(export_traces) == 1
        assert r3["status"] == "interrupted_pending_approval"

    def test_rejected_action_does_not_execute(self, client):
        thread = f"hitl_reject_{uuid.uuid4().hex[:8]}"

        # Turn 1: Staged
        p1 = {"query": "Export summary for document nexuscorp_report", "conversation_id": thread}
        r1 = client.post("/agent/chat", json=p1).json()
        assert r1["status"] == "interrupted_pending_approval"

        # Turn 2: Operator Rejects
        p2 = {"query": "Export summary for document nexuscorp_report", "conversation_id": thread, "approval_status": "rejected"}
        r2 = client.post("/agent/chat", json=p2).json()
        assert r2["status"] == "completed"
        assert "rejected" in r2["answer"].lower()
        assert not any(t["tool_name"] == "export_document_summary" for t in r2["tool_traces"])

    def test_cross_conversation_approval_isolation(self, client):
        thread_a = f"thread_alpha_{uuid.uuid4().hex[:8]}"
        thread_b = f"thread_beta_{uuid.uuid4().hex[:8]}"

        # Thread A stages an action
        client.post("/agent/chat", json={"query": "Export summary for document nexuscorp_report", "conversation_id": thread_a})

        # Thread B attempts to approve Thread A's action
        r_b = client.post("/agent/chat", json={"query": "Export summary for document nexuscorp_report", "conversation_id": thread_b, "approval_status": "approved"}).json()
        # Thread B had no prior staged action, so it cannot approve; it enters interrupted_pending_approval for itself
        assert r_b["status"] == "interrupted_pending_approval"
        assert not any(t["tool_name"] == "export_document_summary" for t in r_b["tool_traces"])

    def test_invalid_approval_status_rejected_by_schema(self, client):
        payload = {
            "query": "Export summary for document nexuscorp_report",
            "conversation_id": f"invalid_{uuid.uuid4().hex[:8]}",
            "approval_status": "malicious_hack",
        }
        resp = client.post("/agent/chat", json=payload)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 7. Phase 5.1: SQLite Checkpoint Persistence & Restart Audits
# ---------------------------------------------------------------------------

class TestDurableMemoryAndRestarts:
    """Verifies that conversation checkpoints survive restarts using SQLite."""

    def test_genuine_process_restart_persistence(self):
        """
        Verify persistence using a genuine process-restart test across real OS processes:
        - Process A runs, creates thread, stages a pending action, and exits cleanly.
        - Process B starts with the same SQLite database, resumes thread with approval.
        - Verifies that state was restored across real OS process boundaries.
        """
        import sys
        import subprocess

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp_db:
            db_path = tmp_db.name

        try:
            # Script for Process A
            proc_a_code = f"""
import asyncio
from app.agent_graph import run_agent, close_sqlite_checkpointer, init_agent_graph

async def main():
    agent_app, saver = await init_agent_graph(db_path=r'{db_path}')
    res = await run_agent(
        query="Export summary for document security_policy",
        thread_id="proc_restart_thread",
        custom_app=agent_app,
    )
    print("PROC_A_STATUS:", res["execution_status"])
    print("PROC_A_PENDING:", res.get("pending_action") is not None)
    await close_sqlite_checkpointer(saver)

asyncio.run(main())
"""
            res_a = subprocess.run(
                [sys.executable, "-c", proc_a_code],
                capture_output=True,
                text=True,
                cwd=str(Path(__file__).parent.parent),
                check=True,
            )
            assert "PROC_A_STATUS: interrupted_pending_approval" in res_a.stdout
            assert "PROC_A_PENDING: True" in res_a.stdout

            # Script for Process B (simulating second application startup on the same DB)
            proc_b_code = f"""
import asyncio
from app.agent_graph import run_agent, close_sqlite_checkpointer, init_agent_graph

async def main():
    agent_app, saver = await init_agent_graph(db_path=r'{db_path}')
    res = await run_agent(
        query="Export summary for document security_policy",
        thread_id="proc_restart_thread",
        approval_status="approved",
        custom_app=agent_app,
    )
    print("PROC_B_STATUS:", res["execution_status"])
    print("PROC_B_TOOLS:", [t["tool_name"] for t in res.get("tool_results", [])])
    await close_sqlite_checkpointer(saver)

asyncio.run(main())
"""
            res_b = subprocess.run(
                [sys.executable, "-c", proc_b_code],
                capture_output=True,
                text=True,
                cwd=str(Path(__file__).parent.parent),
                check=True,
            )
            assert "PROC_B_STATUS: tool_calling" in res_b.stdout or "PROC_B_STATUS: completed" in res_b.stdout
            assert "export_document_summary" in res_b.stdout
        finally:
            if os.path.exists(db_path):
                try:
                    os.remove(db_path)
                except Exception:
                    pass

    @pytest.mark.asyncio
    async def test_conversation_ids_maintain_isolated_checkpoints(self):
        # Distinct threads maintain isolated state
        r_x = await run_agent("What is 100 + 200?", thread_id="iso_thread_x")
        r_y = await run_agent("What is 500 + 500?", thread_id="iso_thread_y")
        assert "300" in r_x["final_answer"]
        assert "1000" in r_y["final_answer"]
        assert r_x["thread_id"] == "iso_thread_x"
        assert r_y["thread_id"] == "iso_thread_y"

    @pytest.mark.asyncio
    async def test_concurrent_requests_handled_safely(self):
        # Verify multiple threads can execute simultaneously without database locking errors
        thread_1 = "concurrent_1"
        thread_2 = "concurrent_2"

        t1 = run_agent("What is 10 + 20?", thread_id=thread_1)
        t2 = run_agent("What is 30 + 40?", thread_id=thread_2)

        r1, r2 = await asyncio.gather(t1, t2)
        assert "30" in r1["final_answer"]
        assert "70" in r2["final_answer"]


# ---------------------------------------------------------------------------
# 8. Phase 5.1: Observability & Privacy Audits
# ---------------------------------------------------------------------------

class TestAgentObservabilityAndPrivacy:
    """Verifies execution tracing, timing, retry tracking, and privacy safeguards."""

    def test_trace_fields_and_privacy_safeguards(self, client):
        resp = client.post("/agent/chat", json={"query": "What is 500 * 2?", "conversation_id": "obs_thread"})
        assert resp.status_code == 200
        data = resp.json()

        # Observability fields present
        assert "steps" in data
        assert "tool_traces" in data
        assert "duration_ms" in data
        assert "retry_count" in data
        assert data["duration_ms"] > 0
        assert data["retry_count"] == 0

        # Privacy check: internal reasoning decisions are NOT exposed in public response
        assert "reasoning_decisions" not in data
        assert "raw_thoughts" not in data
