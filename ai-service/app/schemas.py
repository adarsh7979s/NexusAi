"""
Pydantic schemas for request / response validation.

These schemas define the data contracts for the API. They are intentionally
kept separate from endpoint logic so they can be reused and tested
independently.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Role(str, Enum):
    """Allowed roles in a conversation message."""
    system = "system"
    user = "user"
    assistant = "assistant"


class RetrievalModeEnum(str, Enum):
    """Retrieval strategies for RAG."""
    dense = "dense"
    sparse = "sparse"
    hybrid = "hybrid"


# ---------------------------------------------------------------------------
# Shared / nested models
# ---------------------------------------------------------------------------

class Message(BaseModel):
    """A single message in a conversation."""
    role: Role
    content: str = Field(..., min_length=1, description="Message text")


# ---------------------------------------------------------------------------
# Chat request / response (Phase 1)
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    """Body for POST /chat and POST /chat/stream."""
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The user's question or message",
    )
    conversation_history: list[Message] = Field(
        default_factory=list,
        description="Previous messages in the conversation (optional)",
    )


class ChatResponse(BaseModel):
    """Returned by POST /chat."""
    response: str = Field(..., description="LLM-generated answer")
    model: str = Field(..., description="Model that generated the answer")
    conversation_history: list[Message] = Field(
        ...,
        description="Updated conversation including this exchange",
    )


class HealthStatus(BaseModel):
    """Returned by GET /health."""
    status: str = Field(..., description="Overall service status")
    ollama_connected: bool = Field(..., description="Whether LLM provider is reachable")
    model_available: bool = Field(..., description="Whether the configured model is available")
    model: str = Field(..., description="Configured model name")
    ollama_url: str = Field(..., description="Configured inference base URL or mode")
    embedding_model: str = Field(default="", description="Embedding model name")
    embedding_model_available: bool = Field(default=False, description="Whether the embedding model is available")
    llm_provider: str = Field(default="ollama", description="Active LLM provider backend")
    embed_provider: str = Field(default="ollama", description="Active embedding provider backend")


class AppInfo(BaseModel):
    """Returned by GET /."""
    app: str
    version: str
    description: str
    docs_url: str
    health_url: str


# ---------------------------------------------------------------------------
# Document schemas (Phase 2)
# ---------------------------------------------------------------------------

class DocumentUploadResponse(BaseModel):
    """Returned by POST /documents/upload."""
    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    total_pages: int = Field(..., description="Number of pages in the PDF")
    total_chunks: int = Field(..., description="Number of chunks created")
    message: str = Field(..., description="Status message")


class DocumentInfoResponse(BaseModel):
    """A single document in the list."""
    document_id: str
    document_name: str
    chunk_count: int
    total_pages: int


class DocumentListResponse(BaseModel):
    """Returned by GET /documents."""
    documents: list[DocumentInfoResponse]
    total_count: int


class DocumentDeleteResponse(BaseModel):
    """Returned by POST /documents/{document_id}/delete."""
    document_id: str
    chunks_deleted: int
    message: str


# ---------------------------------------------------------------------------
# RAG schemas (Phase 2 + Phase 3 Advanced RAG)
# ---------------------------------------------------------------------------

class RAGQueryRequest(BaseModel):
    """Body for POST /rag/query."""
    query: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The question to answer using document context",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant chunks to retrieve",
    )
    retrieval_mode: RetrievalModeEnum = Field(
        default=RetrievalModeEnum.hybrid,
        description="Retrieval mode: 'hybrid' (Dense + BM25 with RRF), 'dense' (ChromaDB vectors), or 'sparse' (BM25)",
    )
    enable_query_rewriting: bool = Field(
        default=False,
        description="Whether to rewrite the query using conversation history",
    )
    enable_reranking: bool = Field(
        default=False,
        description="Whether to rerank candidate chunks using local cross-relevance scoring",
    )
    rerank_method: Optional[str] = Field(
        default="llm",
        description="Reranking method: 'llm' (pointwise LLM scoring) or 'cross_score' (lexical-semantic heuristic)",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Restrict search to a specific document ID (optional)",
    )
    document_name: Optional[str] = Field(
        default=None,
        description="Restrict search to a specific document filename (optional)",
    )
    page_number: Optional[int] = Field(
        default=None,
        ge=1,
        description="Restrict search to a specific page number (optional)",
    )
    pipeline: Optional[str] = Field(
        default=None,
        description="Selectable RAG pipeline: 'custom' or 'langchain' (defaults to server config)",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="Optional tenant/user identifier for strict document isolation",
    )
    conversation_history: list[Message] = Field(
        default_factory=list,
        description="Previous conversation turns for context resolution and query rewriting",
    )


class SourceReferenceResponse(BaseModel):
    """A source citation in a RAG response."""
    document_name: str
    page_numbers: list[int]
    chunk_preview: str
    relevance_score: float


class RAGQueryResponse(BaseModel):
    """Returned by POST /rag/query."""
    answer: str
    model: str
    sources: list[SourceReferenceResponse]
    context_chunks_used: int
    query: str
    rewritten_query: Optional[str] = Field(default=None, description="Rewritten standalone search query if rewriting was performed")
    was_rewritten: bool = Field(default=False, description="Whether query rewriting was triggered")
    retrieval_mode: str = Field(default="hybrid", description="Retrieval mode used")
    rerank_applied: bool = Field(default=False, description="Whether reranking was applied")
    pipeline: str = Field(default="custom", description="Execution pipeline used ('custom' or 'langchain')")


class RAGSearchRequest(BaseModel):
    """Body for POST /rag/search."""
    query: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Search query",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of results to return",
    )
    retrieval_mode: RetrievalModeEnum = Field(
        default=RetrievalModeEnum.hybrid,
        description="Retrieval mode: 'hybrid', 'dense', or 'sparse'",
    )
    enable_reranking: bool = Field(
        default=False,
        description="Whether to rerank results using deep relevance scoring",
    )
    rerank_method: Optional[str] = Field(
        default="llm",
        description="Reranking method: 'llm' (pointwise LLM scoring) or 'cross_score' (lexical-semantic heuristic)",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Restrict search to a specific document ID (optional)",
    )
    document_name: Optional[str] = Field(
        default=None,
        description="Restrict search to a specific document filename (optional)",
    )
    page_number: Optional[int] = Field(
        default=None,
        ge=1,
        description="Restrict search to a specific page number (optional)",
    )
    pipeline: Optional[str] = Field(
        default=None,
        description="Selectable RAG pipeline: 'custom' or 'langchain' (defaults to server config)",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="Optional tenant/user identifier for strict document isolation",
    )


class SearchResultResponse(BaseModel):
    """A single search result."""
    chunk_id: str
    content: str
    document_name: str
    page_numbers: list[int]
    distance: float


class RAGSearchResponse(BaseModel):
    """Returned by POST /rag/search."""
    results: list[SearchResultResponse]
    total_results: int
    query: str
    retrieval_mode: str = Field(default="hybrid")
    rerank_applied: bool = Field(default=False)


# ---------------------------------------------------------------------------
# Evaluation Schemas (Phase 3)
# ---------------------------------------------------------------------------

class StrategyMetrics(BaseModel):
    """Evaluation metrics for a specific retrieval strategy."""
    strategy: str
    precision_at_1: float = 0.0
    precision_at_3: float = 0.0
    precision_at_5: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    precision_at_k: float = 0.0  # legacy alias for top_k
    recall_at_k: float = 0.0     # legacy alias for top_k
    mrr: float = 0.0
    avg_latency_ms: float = 0.0


class EvaluationReportResponse(BaseModel):
    """Returned by POST /rag/evaluate."""
    k: int
    total_queries: int
    strategies: list[StrategyMetrics]
    markdown_report: str


# ---------------------------------------------------------------------------
# Agent Schemas (Phase 5: LangGraph & Agentic AI)
# ---------------------------------------------------------------------------

class AgentToolTrace(BaseModel):
    """Trace of an executed tool call."""
    tool_name: str
    args: dict = Field(default_factory=dict)
    result: Any = None
    success: bool = True


class AgentDecisionTrace(BaseModel):
    """Trace of a routing or evaluation decision."""
    node: str
    decision: str
    rationale: str


class AgentChatRequest(BaseModel):
    """Body for POST /agent/chat."""
    query: str = Field(..., min_length=1, max_length=10000, description="User instruction or question for the agent")
    conversation_id: Optional[str] = Field(default="default", description="Session thread ID for conversational memory")
    user_id: Optional[str] = Field(default=None, description="Optional tenant/user identifier for document & checkpoint isolation")
    conversation_history: list[Message] = Field(default_factory=list, description="Optional conversational history context")
    approval_status: Optional[Literal["approved", "rejected"]] = Field(
        default=None,
        description="Provide 'approved' or 'rejected' to resume a pending human-in-the-loop action",
    )


class AgentChatResponse(BaseModel):
    """Returned by POST /agent/chat."""
    answer: str
    status: str = Field(..., description="'completed', 'interrupted_pending_approval', or 'error'")
    conversation_id: str
    steps: list[str]
    tool_traces: list[AgentToolTrace]
    citations: list[SourceReferenceResponse]
    pending_action: Optional[dict] = None
    retry_count: int = Field(default=0, description="Number of query reformulations/retries attempted")
    duration_ms: float = Field(default=0.0, description="Total agent execution duration in milliseconds")
    model: str = Field(default="llama3.2:3b")
