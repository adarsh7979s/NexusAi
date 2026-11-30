"""
Nexus AI — FastAPI application entry point.

Run with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app import config
from app.llm import (
    check_model_available,
    check_ollama_connection,
    generate_response,
    generate_response_stream,
)
from app.embeddings import check_embed_model_available
from app.document_processor import extract_text_from_pdf
from app.chunking import chunk_document
from app.embeddings import generate_embeddings_batch
from app.vector_store import (
    store_chunks,
    delete_document,
    list_documents,
    document_exists,
    sync_bm25_from_vector_store,
)
from app.rag import rag_query, rag_search
from app.retrieval_evaluator import run_retrieval_benchmark, DEFAULT_BENCHMARK_CASES
from app.agent_graph import (
    close_sqlite_checkpointer,
    init_agent_graph,
    run_agent,
)
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    AgentToolTrace,
    AppInfo,
    ChatRequest,
    ChatResponse,
    DocumentDeleteResponse,
    DocumentInfoResponse,
    DocumentListResponse,
    DocumentUploadResponse,
    EvaluationReportResponse,
    HealthStatus,
    Message,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGSearchRequest,
    RAGSearchResponse,
    Role,
    SearchResultResponse,
    SourceReferenceResponse,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager.
    Synchronizes BM25 on startup, initializes the agent graph SQLite checkpointer,
    and cleans up database connections on application shutdown.
    """
    # 1. Startup: Synchronize BM25 with vector store
    try:
        count = sync_bm25_from_vector_store()
        logger.info("Startup complete: indexed %d chunks in BM25", count)
    except Exception as exc:
        logger.warning("Could not sync BM25 on startup: %s", exc)

    # 2. Startup: Initialize Agent Graph with durable SQLite checkpointer
    try:
        agent_app, checkpointer = await init_agent_graph(db_path=config.AGENT_SQLITE_DB)
        app.state.agent_app = agent_app
        app.state.agent_checkpointer = checkpointer
        logger.info(
            "Startup complete: Agent Graph initialized with SQLite checkpointer at '%s'",
            config.AGENT_SQLITE_DB,
        )
    except Exception as exc:
        logger.error("Could not initialize Agent Graph on startup: %s", exc)
        app.state.agent_app = None
        app.state.agent_checkpointer = None

    yield

    # 3. Shutdown: Cleanly close checkpointer
    checkpointer = getattr(app.state, "agent_checkpointer", None)
    if checkpointer is not None:
        await close_sqlite_checkpointer(checkpointer)
        logger.info("Shutdown complete: Closed SQLite agent checkpointer connection")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title=config.APP_TITLE,
    description=config.APP_DESCRIPTION,
    version=config.APP_VERSION,
    lifespan=lifespan,
)

# Allow the React frontend (and Swagger UI) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===================================================================
# GENERAL ENDPOINTS (Phase 1)
# ===================================================================

@app.get("/", response_model=AppInfo, tags=["General"])
async def root():
    """Return basic application information."""
    return AppInfo(
        app=config.APP_TITLE,
        version=config.APP_VERSION,
        description=config.APP_DESCRIPTION,
        docs_url="/docs",
        health_url="/health",
    )


@app.get("/health", response_model=HealthStatus, tags=["General"])
async def health():
    """
    Health-check endpoint.

    Reports whether the application can reach Ollama **and** whether
    the configured models (chat + embedding) are available.
    """
    ollama_ok = await check_ollama_connection()
    model_ok = await check_model_available() if ollama_ok else False
    embed_ok = await check_embed_model_available() if ollama_ok else False

    if ollama_ok and model_ok and embed_ok:
        status = "healthy"
    elif ollama_ok and model_ok:
        status = "degraded"   # embedding model missing
    else:
        status = "degraded"

    return HealthStatus(
        status=status,
        ollama_connected=ollama_ok,
        model_available=model_ok,
        model=config.OLLAMA_MODEL,
        ollama_url=config.OLLAMA_BASE_URL,
        embedding_model=config.OLLAMA_EMBED_MODEL,
        embedding_model_available=embed_ok,
    )


# ===================================================================
# CHAT ENDPOINTS (Phase 1 — preserved)
# ===================================================================

@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Send a message and receive a complete LLM response.

    Optionally include ``conversation_history`` so the model has context
    from prior turns.
    """
    try:
        response_text, model_used = await generate_response(
            user_message=request.message,
            conversation_history=request.conversation_history,
        )

        # Build updated history to return to the caller
        updated_history: list[Message] = list(request.conversation_history)
        updated_history.append(Message(role=Role.user, content=request.message))
        updated_history.append(Message(role=Role.assistant, content=response_text))

        return ChatResponse(
            response=response_text,
            model=model_used,
            conversation_history=updated_history,
        )

    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest):
    """
    Stream the LLM response token-by-token using Server-Sent Events (SSE).

    The client receives ``text/event-stream`` with each token as a
    ``data:`` line.  A final ``data: [DONE]`` sentinel signals completion.
    """

    async def event_generator():
        try:
            async for token in generate_response_stream(
                user_message=request.message,
                conversation_history=request.conversation_history,
            ):
                # SSE format: "data: <payload>\n\n"
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"

        except ConnectionError as exc:
            yield f"data: [ERROR] {exc}\n\n"
        except ValueError as exc:
            yield f"data: [ERROR] {exc}\n\n"
        except RuntimeError as exc:
            yield f"data: [ERROR] {exc}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


# ===================================================================
# DOCUMENT ENDPOINTS (Phase 2)
# ===================================================================

@app.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    tags=["Documents"],
)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF document for RAG processing.

    The document is:
    1. Validated (type, size).
    2. Saved to disk.
    3. Text is extracted page by page.
    4. Text is split into overlapping chunks.
    5. Each chunk is embedded via Ollama.
    6. Chunks + embeddings are stored in ChromaDB.
    """
    # --- Validate file type ---
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    ext = Path(file.filename).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(config.ALLOWED_EXTENSIONS)}",
        )

    # --- Validate file size ---
    contents = await file.read()
    if len(contents) > config.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {config.MAX_UPLOAD_SIZE_MB} MB",
        )
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="File is empty")

    # --- Generate document ID (hash-based to avoid duplicates) ---
    file_hash = hashlib.sha256(contents).hexdigest()[:16]
    document_id = f"{Path(file.filename).stem}_{file_hash}"

    # Check for duplicate
    if document_exists(document_id):
        raise HTTPException(
            status_code=409,
            detail=f"Document '{file.filename}' has already been uploaded (ID: {document_id})",
        )

    # --- Save to disk ---
    save_path = config.UPLOAD_DIR / f"{document_id}{ext}"
    try:
        save_path.write_bytes(contents)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {exc}")

    # --- Extract text ---
    try:
        doc_text = extract_text_from_pdf(save_path)
    except (FileNotFoundError, ValueError) as exc:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    if not doc_text.has_content:
        save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"PDF '{file.filename}' has no extractable text (may be image-only or encrypted)",
        )

    # --- Chunk ---
    chunks = chunk_document(
        doc_text,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        document_id=document_id,
    )
    if not chunks:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="No text chunks could be created from this document")

    # --- Embed ---
    try:
        texts = [c.content for c in chunks]
        embeddings = await generate_embeddings_batch(texts)
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {exc}")

    # --- Store in ChromaDB ---
    stored = store_chunks(chunks, embeddings, document_id=document_id)

    logger.info(
        "Uploaded '%s': %d pages, %d chunks, %d stored",
        file.filename, doc_text.total_pages, len(chunks), stored,
    )

    return DocumentUploadResponse(
        document_id=document_id,
        filename=file.filename,
        total_pages=doc_text.total_pages,
        total_chunks=stored,
        message=f"Document '{file.filename}' uploaded and processed successfully",
    )


@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def get_documents():
    """List all uploaded documents."""
    docs = list_documents()
    return DocumentListResponse(
        documents=[
            DocumentInfoResponse(
                document_id=d.document_id,
                document_name=d.document_name,
                chunk_count=d.chunk_count,
                total_pages=d.total_pages,
            )
            for d in docs
        ],
        total_count=len(docs),
    )


@app.post(
    "/documents/{document_id}/delete",
    response_model=DocumentDeleteResponse,
    tags=["Documents"],
)
async def delete_doc(document_id: str):
    """Delete a document and all its chunks from the vector store."""
    deleted = delete_document(document_id)

    if deleted == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_id}' not found",
        )

    # Also remove the file from disk
    for f in config.UPLOAD_DIR.glob(f"{document_id}.*"):
        f.unlink(missing_ok=True)

    return DocumentDeleteResponse(
        document_id=document_id,
        chunks_deleted=deleted,
        message=f"Document '{document_id}' deleted ({deleted} chunks removed)",
    )


# ===================================================================
# RAG ENDPOINTS (Phase 2 + Phase 3 Advanced RAG)
# ===================================================================

@app.post("/rag/query", response_model=RAGQueryResponse, tags=["RAG"])
async def rag_query_endpoint(request: RAGQueryRequest):
    """
    Ask a question and get an answer based on uploaded documents.

    Supports Advanced RAG capabilities:
    - Hybrid Search (combines dense vectors and BM25 keywords using RRF)
    - Contextual Query Rewriting (resolves conversational references and pronouns)
    - Deep Relevance Reranking
    - Metadata Filtering (by document_id, document_name, page_number)
    """
    try:
        result = await rag_query(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
            document_name=request.document_name,
            page_number=request.page_number,
            retrieval_mode=request.retrieval_mode.value,
            enable_query_rewriting=request.enable_query_rewriting,
            enable_reranking=request.enable_reranking,
            rerank_method=request.rerank_method or "llm",
            conversation_history=request.conversation_history,
            pipeline=request.pipeline,
        )
        return RAGQueryResponse(
            answer=result.answer,
            model=result.model,
            sources=[
                SourceReferenceResponse(
                    document_name=s.document_name,
                    page_numbers=s.page_numbers,
                    chunk_preview=s.chunk_preview,
                    relevance_score=s.relevance_score,
                )
                for s in result.sources
            ],
            context_chunks_used=result.context_chunks_used,
            query=result.query,
            rewritten_query=result.rewritten_query,
            was_rewritten=result.was_rewritten,
            retrieval_mode=result.retrieval_mode,
            rerank_applied=result.rerank_applied,
            pipeline=getattr(result, "pipeline", "custom"),
        )
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/rag/search", response_model=RAGSearchResponse, tags=["RAG"])
async def rag_search_endpoint(request: RAGSearchRequest):
    """
    Search for relevant document chunks without generating an LLM answer.

    Supports:
    - Hybrid (Dense + BM25 with RRF), Dense, or Sparse retrieval modes
    - Reranking
    - Metadata Filtering (document_id, document_name, page_number)
    """
    try:
        results = await rag_search(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
            document_name=request.document_name,
            page_number=request.page_number,
            retrieval_mode=request.retrieval_mode.value,
            enable_reranking=request.enable_reranking,
            rerank_method=request.rerank_method or "llm",
        )
        return RAGSearchResponse(
            results=[
                SearchResultResponse(
                    chunk_id=r.chunk_id,
                    content=r.content,
                    document_name=r.document_name,
                    page_numbers=r.page_numbers,
                    distance=r.distance,
                )
                for r in results
            ],
            total_results=len(results),
            query=request.query,
            retrieval_mode=request.retrieval_mode.value,
            rerank_applied=request.enable_reranking,
        )
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/rag/evaluate", response_model=EvaluationReportResponse, tags=["RAG"])
async def evaluate_rag_endpoint(top_k: int = 3):
    """
    Run empirical retrieval evaluation comparing:
    1. Dense Retrieval (ChromaDB vectors)
    2. Sparse Retrieval (BM25Okapi keywords)
    3. Hybrid Retrieval (Dense + BM25 with RRF)
    4. Hybrid Retrieval + Reranking

    Returns calculated Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).
    """
    try:
        metrics, report_md = await run_retrieval_benchmark(top_k=top_k)
        return EvaluationReportResponse(
            k=top_k,
            total_queries=len(DEFAULT_BENCHMARK_CASES),
            strategies=metrics,
            markdown_report=report_md,
        )
    except Exception as exc:
        logger.error("Evaluation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}")


# ===================================================================
# AGENT ENDPOINTS (Phase 5: LangGraph & Agentic AI)
# ===================================================================

@app.post("/agent/chat", response_model=AgentChatResponse, tags=["Agent"])
async def agent_chat_endpoint(request: AgentChatRequest):
    """
    Chat with the autonomous Nexus AI agent using stateful LangGraph workflows.
    Supports dynamic query analysis, tool execution, hybrid RAG retrieval,
    human-in-the-loop approval, and multi-turn session memory.
    """
    start_time = time.perf_counter()
    try:
        history_dicts = [
            {"role": msg.role.value if hasattr(msg.role, "value") else str(msg.role), "content": msg.content}
            for msg in request.conversation_history
        ]
        agent_app = getattr(app.state, "agent_app", None)
        state = await run_agent(
            query=request.query,
            thread_id=request.conversation_id or "default",
            conversation_history=history_dicts,
            approval_status=request.approval_status,
            custom_app=agent_app,
        )

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        tool_traces = [
            AgentToolTrace(
                tool_name=t["tool_name"],
                args=t.get("args", {}),
                result=t.get("result"),
                success=t.get("success", True),
            )
            for t in state.get("tool_results", [])
        ]

        citations = [
            SourceReferenceResponse(
                document_name=c["document_name"],
                page_numbers=c["page_numbers"],
                chunk_preview=c["chunk_preview"],
                relevance_score=c["relevance_score"],
            )
            for c in state.get("citations", [])
        ]

        return AgentChatResponse(
            answer=state.get("final_answer", ""),
            status=state.get("execution_status", "completed"),
            conversation_id=request.conversation_id or "default",
            steps=state.get("steps_taken", []),
            tool_traces=tool_traces,
            citations=citations,
            pending_action=state.get("pending_action"),
            retry_count=state.get("retry_count", 0),
            duration_ms=duration_ms,
            model=config.OLLAMA_MODEL,
        )
    except Exception as exc:
        logger.error("Agent execution failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}")
