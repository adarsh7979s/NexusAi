"""
Controlled Agent Tools module.

Implements discrete, typed tools for:
1. Document Search (Hybrid BM25 + Vector retrieval)
2. Document Metadata Listing
3. Specific Document Search
4. Safe Mathematical Calculator (AST-parsed; zero arbitrary code execution)
5. Sensitive Action (Export summary for human-in-the-loop approval)
"""

from __future__ import annotations

import ast
import logging
import math
import operator
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.rag import rag_search
from app import vector_store

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool 1: Document Search
# ---------------------------------------------------------------------------

class SearchDocumentsInput(BaseModel):
    query: str = Field(..., description="The search query to find relevant document passages")
    top_k: int = Field(default=5, ge=1, le=10, description="Maximum number of chunks to retrieve")


async def search_documents_tool(query: str, top_k: int = 5, user_id: Optional[str] = None) -> Dict[str, Any]:
    """Search all uploaded enterprise documents using hybrid retrieval and reranking."""
    results = await rag_search(
        query=query,
        top_k=top_k,
        user_id=user_id,
        retrieval_mode="hybrid",
        enable_reranking=True,
        rerank_method="cross_score",
    )
    return {
        "query": query,
        "count": len(results),
        "results": [
            {
                "chunk_id": r.chunk_id,
                "content": r.content,
                "document_name": r.document_name,
                "page_numbers": r.page_numbers,
                "relevance_score": round(1.0 - r.distance, 4),
            }
            for r in results
        ],
    }


# ---------------------------------------------------------------------------
# Tool 2: Document Metadata
# ---------------------------------------------------------------------------

async def list_available_documents_tool(user_id: Optional[str] = None) -> Dict[str, Any]:
    """List all enterprise documents currently indexed in Nexus AI."""
    docs = vector_store.list_documents(user_id=user_id) if user_id is not None else vector_store.list_documents()
    return {
        "total_documents": len(docs),
        "documents": [
            {
                "document_id": d.document_id,
                "document_name": d.document_name,
                "chunk_count": d.chunk_count,
                "total_pages": d.total_pages,
            }
            for d in docs
        ],
    }


# ---------------------------------------------------------------------------
# Tool 3: Specific Document Search
# ---------------------------------------------------------------------------

class SearchSpecificDocumentInput(BaseModel):
    query: str = Field(..., description="The question or keywords to search for")
    document_name_or_id: str = Field(..., description="Name or ID of the specific target document")
    top_k: int = Field(default=5, ge=1, le=10, description="Maximum number of chunks to return")


async def search_specific_document_tool(
    query: str,
    document_name_or_id: str,
    top_k: int = 5,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Search within a specifically targeted document."""
    docs = vector_store.list_documents(user_id=user_id) if user_id is not None else vector_store.list_documents()
    target_id: Optional[str] = None
    target_name: Optional[str] = None

    clean_target = document_name_or_id.lower().strip()
    for d in docs:
        if d.document_id.lower() == clean_target or d.document_name.lower() == clean_target:
            target_id = d.document_id
            target_name = d.document_name
            break
        if clean_target in d.document_name.lower() or clean_target in d.document_id.lower():
            target_id = d.document_id
            target_name = d.document_name

    if not target_id:
        return {
            "query": query,
            "target": document_name_or_id,
            "error": f"Document '{document_name_or_id}' was not found in the indexed repository.",
            "results": [],
        }

    results = await rag_search(
        query=query,
        top_k=top_k,
        document_id=target_id,
        user_id=user_id,
        retrieval_mode="hybrid",
        enable_reranking=True,
        rerank_method="cross_score",
    )

    return {
        "query": query,
        "document_id": target_id,
        "document_name": target_name,
        "count": len(results),
        "results": [
            {
                "chunk_id": r.chunk_id,
                "content": r.content,
                "document_name": r.document_name,
                "page_numbers": r.page_numbers,
                "relevance_score": round(1.0 - r.distance, 4),
            }
            for r in results
        ],
    }


# ---------------------------------------------------------------------------
# Tool 4: Safe Mathematical Calculator (AST-evaluated)
# ---------------------------------------------------------------------------

MAX_EXPRESSION_LENGTH = 200
MAX_AST_NODES = 50
MAX_AST_DEPTH = 10
MAX_EXPONENT_VALUE = 100
MAX_NUMERIC_MAGNITUDE = 1e15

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


def _check_ast_depth(node: ast.AST, current_depth: int = 1) -> int:
    """Calculate the maximum nesting depth of an AST tree."""
    if current_depth > MAX_AST_DEPTH:
        raise ValueError(f"Expression exceeds maximum nesting depth of {MAX_AST_DEPTH}")
    max_d = current_depth
    for child in ast.iter_child_nodes(node):
        max_d = max(max_d, _check_ast_depth(child, current_depth + 1))
    return max_d


def _safe_eval_node(node: ast.AST) -> float:
    """Recursively evaluate an AST node restricting only to safe mathematical operations."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("Boolean constants are not permitted in arithmetic expressions")
        if isinstance(node.value, (int, float)):
            val = float(node.value)
            if math.isnan(val) or math.isinf(val):
                raise ValueError("NaN or Infinite values are not permitted")
            if abs(val) > MAX_NUMERIC_MAGNITUDE:
                raise ValueError(f"Numeric value exceeds maximum allowed magnitude ({MAX_NUMERIC_MAGNITUDE:.0e})")
            return val
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")

        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)

        # Division / Modulo by zero checks
        if op_type in (ast.Div, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("Division by zero is undefined")
        elif op_type is ast.Mod:
            if right == 0:
                raise ZeroDivisionError("Modulo by zero is undefined")
        elif op_type is ast.Pow:
            if abs(right) > MAX_EXPONENT_VALUE:
                raise ValueError(f"Exponent exceeds maximum safe limit of {MAX_EXPONENT_VALUE}")
            if left < 0 and not right.is_integer():
                raise ValueError("Negative base with non-integer exponent produces complex numbers")

        res = _SAFE_OPERATORS[op_type](left, right)

        if isinstance(res, complex) or getattr(res, "imag", 0) != 0:
            raise ValueError("Complex numbers are not supported")

        res_float = float(res)
        if math.isnan(res_float) or math.isinf(res_float):
            raise ValueError("Calculation resulted in NaN or Infinity")
        if abs(res_float) > MAX_NUMERIC_MAGNITUDE:
            raise ValueError(f"Calculation result exceeds maximum allowed magnitude ({MAX_NUMERIC_MAGNITUDE:.0e})")

        return res_float

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = _safe_eval_node(node.operand)
        res = _SAFE_OPERATORS[op_type](operand)
        res_float = float(res)
        if math.isnan(res_float) or math.isinf(res_float):
            raise ValueError("Calculation resulted in NaN or Infinity")
        if abs(res_float) > MAX_NUMERIC_MAGNITUDE:
            raise ValueError(f"Calculation result exceeds maximum allowed magnitude ({MAX_NUMERIC_MAGNITUDE:.0e})")
        return res_float

    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def calculate_tool(expression: str) -> Dict[str, Any]:
    """
    Safely evaluate a mathematical arithmetic expression without arbitrary code execution.
    Applies strict AST node counting, depth checking, numeric magnitude limits, and zero-division guards.
    """
    if not expression or not expression.strip():
        return {
            "expression": expression,
            "error": "Empty mathematical expression",
            "success": False,
        }

    # Clean expression: remove leading conversational phrases, $, commas, and trailing ?
    cleaned = re.sub(r"^(?:what\s+is|calculate|compute)\s*", "", expression.strip(), flags=re.IGNORECASE)
    cleaned = cleaned.rstrip("?").replace("$", "").replace(",", "").strip()

    if len(cleaned) > MAX_EXPRESSION_LENGTH:
        return {
            "expression": expression,
            "error": f"Invalid calculation: Expression length ({len(cleaned)}) exceeds limit of {MAX_EXPRESSION_LENGTH} characters",
            "success": False,
        }

    # Regex guard against deeply nested parentheses designed to exhaust parsers
    if re.search(r"\({6,}", cleaned):
        return {
            "expression": expression,
            "error": f"Invalid calculation: Expression exceeds maximum nesting depth of {MAX_AST_DEPTH}",
            "success": False,
        }

    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as syn_err:
        return {
            "expression": expression,
            "error": f"Invalid calculation: Invalid syntax in mathematical expression: {syn_err.msg}",
            "success": False,
        }
    except Exception as exc:
        return {
            "expression": expression,
            "error": f"Invalid calculation: Failed to parse mathematical expression: {exc}",
            "success": False,
        }

    node_count = sum(1 for _ in ast.walk(parsed))
    if node_count > MAX_AST_NODES:
        return {
            "expression": expression,
            "error": f"Invalid calculation: Expression complexity ({node_count} AST nodes) exceeds limit of {MAX_AST_NODES} nodes",
            "success": False,
        }

    try:
        _check_ast_depth(parsed)
        result = _safe_eval_node(parsed)
        formatted = int(result) if result.is_integer() else round(result, 4)
        return {
            "expression": expression,
            "result": formatted,
            "success": True,
        }
    except ZeroDivisionError as zde:
        return {
            "expression": expression,
            "error": f"Invalid calculation: {zde}",
            "success": False,
        }
    except ValueError as ve:
        return {
            "expression": expression,
            "error": f"Invalid calculation: {ve}",
            "success": False,
        }
    except OverflowError:
        return {
            "expression": expression,
            "error": "Invalid calculation: Numeric overflow in mathematical calculation",
            "success": False,
        }
    except Exception as exc:
        return {
            "expression": expression,
            "error": f"Invalid calculation: {exc}",
            "success": False,
        }


# ---------------------------------------------------------------------------
# Tool 5: Sensitive Action (Requires Human Approval)
# ---------------------------------------------------------------------------

def export_document_summary_tool(
    document_id: str,
    summary_format: str = "markdown",
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Simulated sensitive action that packages an export of an enterprise document summary.
    Designated for human-in-the-loop approval.
    """
    docs = vector_store.list_documents(user_id=user_id) if user_id is not None else vector_store.list_documents()
    matched = next((d for d in docs if d.document_id == document_id or d.document_name == document_id), None)
    if not matched:
        return {
            "success": False,
            "error": f"Document '{document_id}' not found.",
        }

    return {
        "success": True,
        "action": "export_document_summary",
        "document_id": matched.document_id,
        "document_name": matched.document_name,
        "format": summary_format,
        "message": f"Summary export generated successfully for '{matched.document_name}'.",
    }
