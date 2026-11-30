"""
Tests for Nexus AI — Phase 1 + Phase 2.

Phase 1 tests are preserved; Phase 2 adds:
- PDF text extraction
- Chunking
- Embedding generation
- Vector storage and retrieval
- RAG answer generation
- Document upload validation
- Integration tests with real Ollama
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

import pytest
import httpx
from fastapi.testclient import TestClient

from app.main import app
from app.document_processor import extract_text_from_pdf, DocumentText, PageText
from app.chunking import chunk_document, TextChunk


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    """Synchronous test client."""
    return TestClient(app)


@pytest.fixture
def sample_document_text():
    """A DocumentText fixture for testing chunking."""
    return DocumentText(
        filename="test_report.pdf",
        total_pages=2,
        pages=[
            PageText(
                page_number=1,
                content=(
                    "Machine learning is a subset of artificial intelligence. "
                    "It allows systems to learn from data. "
                    "Deep learning uses neural networks with many layers."
                ),
            ),
            PageText(
                page_number=2,
                content=(
                    "Natural language processing enables computers to understand text. "
                    "Transformers have revolutionized NLP since 2017. "
                    "BERT and GPT are popular transformer models."
                ),
            ),
        ],
    )


@pytest.fixture
def sample_pdf_path():
    """Create a minimal valid PDF for testing."""
    # Minimal PDF content
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        b"4 0 obj\n<< /Length 44 >>\nstream\nBT /F1 12 Tf 100 700 Td (Hello World) Tj ET\nendstream\nendobj\n"
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"0000000115 00000 n \n0000000266 00000 n \n0000000360 00000 n \n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n441\n%%EOF\n"
    )
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_content)
        path = f.name
    yield path
    os.unlink(path)


# ===========================================================================
# Phase 1 Tests (preserved)
# ===========================================================================

class TestRootEndpoint:
    def test_root_returns_app_info(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["app"] == "Nexus AI"
        assert "version" in data
        assert data["docs_url"] == "/docs"
        assert data["health_url"] == "/health"


class TestHealthEndpoint:
    @patch("app.main.check_ollama_connection", new_callable=AsyncMock, return_value=True)
    @patch("app.main.check_model_available", new_callable=AsyncMock, return_value=True)
    @patch("app.main.check_embed_model_available", new_callable=AsyncMock, return_value=True)
    def test_health_healthy(self, mock_embed, mock_model, mock_conn, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["ollama_connected"] is True
        assert data["model_available"] is True

    @patch("app.main.check_ollama_connection", new_callable=AsyncMock, return_value=False)
    def test_health_ollama_down(self, mock_conn, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["ollama_connected"] is False
        assert data["model_available"] is False

    @patch("app.main.check_ollama_connection", new_callable=AsyncMock, return_value=True)
    @patch("app.main.check_model_available", new_callable=AsyncMock, return_value=True)
    @patch("app.main.check_embed_model_available", new_callable=AsyncMock, return_value=False)
    def test_health_embed_model_missing(self, mock_embed, mock_model, mock_conn, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["embedding_model_available"] is False


class TestChatValidation:
    def test_empty_message_rejected(self, client):
        response = client.post("/chat", json={"message": ""})
        assert response.status_code == 422

    def test_missing_message_rejected(self, client):
        response = client.post("/chat", json={})
        assert response.status_code == 422

    def test_invalid_role_in_history(self, client):
        response = client.post("/chat", json={
            "message": "Hello",
            "conversation_history": [
                {"role": "invalid_role", "content": "test"}
            ]
        })
        assert response.status_code == 422


class TestChatEndpoint:
    @patch("app.main.generate_response", new_callable=AsyncMock)
    def test_chat_success(self, mock_llm, client):
        mock_llm.return_value = ("Hello! How can I help?", "llama3.2:3b")
        response = client.post("/chat", json={"message": "Hello"})
        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Hello! How can I help?"
        assert data["model"] == "llama3.2:3b"
        assert len(data["conversation_history"]) == 2

    @patch("app.main.generate_response", new_callable=AsyncMock)
    def test_chat_with_history(self, mock_llm, client):
        mock_llm.return_value = ("The capital is Paris.", "llama3.2:3b")
        response = client.post("/chat", json={
            "message": "What is the capital of France?",
            "conversation_history": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]
        })
        assert response.status_code == 200
        data = response.json()
        assert len(data["conversation_history"]) == 4

    @patch("app.main.generate_response", new_callable=AsyncMock,
           side_effect=ConnectionError("Cannot connect to Ollama"))
    def test_chat_ollama_unreachable(self, mock_llm, client):
        response = client.post("/chat", json={"message": "Hello"})
        assert response.status_code == 503

    @patch("app.main.generate_response", new_callable=AsyncMock,
           side_effect=ValueError("Model 'xyz' not found"))
    def test_chat_model_not_found(self, mock_llm, client):
        response = client.post("/chat", json={"message": "Hello"})
        assert response.status_code == 404


# ===========================================================================
# Phase 2: PDF extraction tests
# ===========================================================================

class TestPDFExtraction:
    def test_extract_valid_pdf(self, sample_pdf_path):
        result = extract_text_from_pdf(sample_pdf_path)
        assert result.total_pages >= 1
        assert isinstance(result.pages, list)
        assert result.filename.endswith(".pdf")

    def test_extract_nonexistent_pdf(self):
        with pytest.raises(FileNotFoundError):
            extract_text_from_pdf("/nonexistent/fake.pdf")

    def test_extract_invalid_file(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False, mode="w") as f:
            f.write("This is not a PDF")
            path = f.name
        try:
            with pytest.raises(ValueError, match="Cannot read PDF"):
                extract_text_from_pdf(path)
        finally:
            os.unlink(path)


# ===========================================================================
# Phase 2: Chunking tests
# ===========================================================================

class TestChunking:
    def test_chunk_basic(self, sample_document_text):
        chunks = chunk_document(sample_document_text, chunk_size=200, chunk_overlap=50)
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.content
            assert chunk.document_name == "test_report.pdf"
            assert len(chunk.page_numbers) > 0

    def test_chunk_preserves_metadata(self, sample_document_text):
        chunks = chunk_document(sample_document_text, chunk_size=500, chunk_overlap=50)
        assert all(c.document_name == "test_report.pdf" for c in chunks)
        # Every chunk should have at least one page number
        assert all(len(c.page_numbers) > 0 for c in chunks)

    def test_chunk_ids_unique(self, sample_document_text):
        chunks = chunk_document(sample_document_text, chunk_size=100, chunk_overlap=20)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_overlap_too_large(self, sample_document_text):
        with pytest.raises(ValueError, match="chunk_overlap must be smaller"):
            chunk_document(sample_document_text, chunk_size=100, chunk_overlap=100)

    def test_chunk_empty_document(self):
        empty_doc = DocumentText(filename="empty.pdf", total_pages=1, pages=[
            PageText(page_number=1, content=""),
        ])
        chunks = chunk_document(empty_doc, chunk_size=500, chunk_overlap=100)
        assert len(chunks) == 0


# ===========================================================================
# Phase 2: Embedding tests (mocked)
# ===========================================================================

class TestEmbeddings:
    @patch("app.embeddings._get_client")
    @pytest.mark.asyncio
    async def test_generate_embedding(self, mock_get_client):
        mock_client = AsyncMock()
        mock_result = MagicMock()
        mock_result.embeddings = [[0.1, 0.2, 0.3]]
        mock_client.embed = AsyncMock(return_value=mock_result)
        mock_get_client.return_value = mock_client

        from app.embeddings import generate_embedding
        vec = await generate_embedding("test text")
        assert vec == [0.1, 0.2, 0.3]

    @patch("app.embeddings._get_client")
    @pytest.mark.asyncio
    async def test_generate_embeddings_batch(self, mock_get_client):
        mock_client = AsyncMock()
        mock_result = MagicMock()
        mock_result.embeddings = [[0.1, 0.2]]
        mock_client.embed = AsyncMock(return_value=mock_result)
        mock_get_client.return_value = mock_client

        from app.embeddings import generate_embeddings_batch
        vecs = await generate_embeddings_batch(["hello", "world"])
        assert len(vecs) == 2
        assert vecs[0] == [0.1, 0.2]


# ===========================================================================
# Phase 2: Vector store tests
# ===========================================================================

class TestVectorStore:
    @pytest.fixture(autouse=True)
    def _use_temp_chroma(self, tmp_path):
        """Use a temporary ChromaDB for each test."""
        import uuid
        import app.vector_store as vs
        import app.config as cfg
        # Override config
        original_dir = cfg.CHROMA_PERSIST_DIR
        original_name = cfg.CHROMA_COLLECTION_NAME
        cfg.CHROMA_PERSIST_DIR = str(tmp_path / "chroma_test")
        cfg.CHROMA_COLLECTION_NAME = f"test_{uuid.uuid4().hex[:8]}"
        vs.reset_collection()
        yield
        vs.reset_collection()
        cfg.CHROMA_PERSIST_DIR = original_dir
        cfg.CHROMA_COLLECTION_NAME = original_name

    def test_store_and_search(self):
        from app.vector_store import store_chunks, search_similar

        chunks = [
            TextChunk(
                chunk_id="doc1::chunk-0",
                content="Machine learning is a subset of AI",
                document_name="report.pdf",
                page_numbers=[1],
                chunk_index=0,
            ),
            TextChunk(
                chunk_id="doc1::chunk-1",
                content="Cooking pasta requires boiling water",
                document_name="report.pdf",
                page_numbers=[2],
                chunk_index=1,
            ),
        ]
        embeddings = [
            [1.0, 0.0, 0.0],  # "AI" direction
            [0.0, 1.0, 0.0],  # "Cooking" direction
        ]

        stored = store_chunks(chunks, embeddings, document_id="doc1")
        assert stored == 2

        # Search near the AI direction
        results = search_similar([0.9, 0.1, 0.0], top_k=2)
        assert len(results) == 2
        assert results[0].document_name == "report.pdf"
        # First result should be the AI chunk (closer)
        assert "Machine learning" in results[0].content

    def test_delete_document(self):
        from app.vector_store import store_chunks, delete_document, list_documents

        chunks = [
            TextChunk(
                chunk_id="doc2::chunk-0",
                content="Some text",
                document_name="to_delete.pdf",
                page_numbers=[1],
                chunk_index=0,
            ),
        ]
        store_chunks(chunks, [[1.0, 0.0, 0.0]], document_id="doc2")
        assert len(list_documents()) == 1

        deleted = delete_document("doc2")
        assert deleted == 1
        assert len(list_documents()) == 0

    def test_list_documents(self):
        from app.vector_store import store_chunks, list_documents

        for doc_id, name in [("d1", "a.pdf"), ("d2", "b.pdf")]:
            chunks = [TextChunk(
                chunk_id=f"{doc_id}::chunk-0",
                content="text",
                document_name=name,
                page_numbers=[1],
                chunk_index=0,
            )]
            store_chunks(chunks, [[1.0, 0.0, 0.0]], document_id=doc_id)

        docs = list_documents()
        assert len(docs) == 2
        names = {d.document_name for d in docs}
        assert names == {"a.pdf", "b.pdf"}

    def test_empty_search(self):
        from app.vector_store import search_similar
        results = search_similar([1.0, 0.0, 0.0], top_k=5)
        assert results == []

    def test_document_exists(self):
        from app.vector_store import store_chunks, document_exists

        assert not document_exists("missing")

        chunks = [TextChunk(
            chunk_id="e::chunk-0", content="x",
            document_name="e.pdf", page_numbers=[1], chunk_index=0,
        )]
        store_chunks(chunks, [[1.0, 0.0, 0.0]], document_id="e")
        assert document_exists("e")


# ===========================================================================
# Phase 2: Document upload endpoint tests (mocked)
# ===========================================================================

class TestDocumentUpload:
    def test_upload_non_pdf_rejected(self, client):
        """Non-PDF file should be rejected."""
        import io
        response = client.post(
            "/documents/upload",
            files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    def test_upload_empty_file_rejected(self, client):
        """Empty file should be rejected."""
        import io
        response = client.post(
            "/documents/upload",
            files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
        )
        assert response.status_code == 400

    def test_upload_no_file(self, client):
        """Missing file should return 422."""
        response = client.post("/documents/upload")
        assert response.status_code == 422


# ===========================================================================
# Phase 2: RAG endpoint validation tests
# ===========================================================================

class TestRAGValidation:
    def test_rag_query_empty_message(self, client):
        response = client.post("/rag/query", json={"query": ""})
        assert response.status_code == 422

    def test_rag_search_empty_message(self, client):
        response = client.post("/rag/search", json={"query": ""})
        assert response.status_code == 422

    def test_rag_query_top_k_bounds(self, client):
        response = client.post("/rag/query", json={"query": "test", "top_k": 0})
        assert response.status_code == 422
        response = client.post("/rag/query", json={"query": "test", "top_k": 100})
        assert response.status_code == 422


# ===========================================================================
# Phase 2: RAG endpoint with mocked pipeline
# ===========================================================================

class TestRAGEndpoints:
    @patch("app.main.rag_query", new_callable=AsyncMock)
    def test_rag_query_success(self, mock_rq, client):
        from app.rag import RAGResponse, SourceReference
        mock_rq.return_value = RAGResponse(
            answer="The answer is 42.",
            model="llama3.2:3b",
            sources=[SourceReference(
                document_name="guide.pdf",
                page_numbers=[3],
                chunk_preview="...the answer is 42...",
                relevance_score=0.95,
            )],
            context_chunks_used=1,
            query="What is the answer?",
        )
        response = client.post("/rag/query", json={"query": "What is the answer?"})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "The answer is 42."
        assert len(data["sources"]) == 1
        assert data["sources"][0]["document_name"] == "guide.pdf"
        assert data["context_chunks_used"] == 1

    @patch("app.main.rag_query", new_callable=AsyncMock)
    def test_rag_query_no_documents(self, mock_rq, client):
        from app.rag import RAGResponse
        mock_rq.return_value = RAGResponse(
            answer="I could not find any relevant information.",
            model="",
            sources=[],
            context_chunks_used=0,
            query="Unknown question",
        )
        response = client.post("/rag/query", json={"query": "Unknown question"})
        assert response.status_code == 200
        data = response.json()
        assert data["context_chunks_used"] == 0
        assert len(data["sources"]) == 0

    @patch("app.main.rag_search", new_callable=AsyncMock)
    def test_rag_search_success(self, mock_rs, client):
        from app.vector_store import SearchResult
        mock_rs.return_value = [SearchResult(
            chunk_id="doc::chunk-0",
            content="Relevant text here",
            document_name="report.pdf",
            page_numbers=[1, 2],
            distance=0.15,
        )]
        response = client.post("/rag/search", json={"query": "Find relevant text"})
        assert response.status_code == 200
        data = response.json()
        assert data["total_results"] == 1
        assert data["results"][0]["document_name"] == "report.pdf"


# ===========================================================================
# Integration tests (require Ollama running)
# ===========================================================================

class TestIntegration:
    @pytest.fixture(autouse=True)
    def _check_ollama(self):
        try:
            r = httpx.get("http://localhost:11434/api/tags", timeout=5)
            r.raise_for_status()
        except Exception:
            pytest.skip("Ollama is not running — skipping integration tests")

    def test_real_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["ollama_connected"] is True

    def test_real_chat(self, client):
        response = client.post("/chat", json={
            "message": "What is 2 + 2? Reply with just the number."
        })
        assert response.status_code == 200
        data = response.json()
        assert len(data["response"]) > 0
        assert data["model"] == "llama3.2:3b"


class TestEmbeddingIntegration:
    """Integration tests for real embedding generation."""

    @pytest.fixture(autouse=True)
    def _check_ollama_embed(self):
        try:
            r = httpx.get("http://localhost:11434/api/tags", timeout=5)
            r.raise_for_status()
            models = r.json().get("models", [])
            names = [m["name"] for m in models]
            if "nomic-embed-text:latest" not in names and "nomic-embed-text" not in names:
                pytest.skip("nomic-embed-text not available")
        except Exception:
            pytest.skip("Ollama is not running")

    @pytest.mark.asyncio
    async def test_real_embedding(self):
        from app.embeddings import generate_embedding
        vec = await generate_embedding("Machine learning is fascinating")
        assert isinstance(vec, list)
        assert len(vec) > 100  # nomic-embed-text produces 768-dim vectors
        assert all(isinstance(v, float) for v in vec)

    @pytest.mark.asyncio
    async def test_real_embedding_batch(self):
        from app.embeddings import generate_embeddings_batch
        vecs = await generate_embeddings_batch(["hello", "world"])
        assert len(vecs) == 2
        assert len(vecs[0]) == len(vecs[1])
        assert len(vecs[0]) > 100



# ===========================================================================
# Phase 3: Advanced RAG Tests
# ===========================================================================

class TestBM25Retriever:
    """Unit tests for BM25 keyword retrieval."""

    def test_tokenize(self):
        from app.bm25_retriever import tokenize
        tokens = tokenize("Project Orion launched in Q3 with ISO-27001 and $450M revenue!")
        assert "project" in tokens
        assert "orion" in tokens
        assert "q3" in tokens
        assert "iso-27001" in tokens
        assert "450m" in tokens
        assert "in" not in tokens  # stopword filtered
        assert "and" not in tokens  # stopword filtered

    def test_bm25_indexing_and_search(self):
        from app.bm25_retriever import BM25Index
        from app.chunking import TextChunk

        index = BM25Index()
        chunks = [
            TextChunk(
                chunk_id="c1",
                content="NexusCorp revenue was $450 million in FY2024.",
                document_name="finances.pdf",
                page_numbers=[1],
                chunk_index=0,
            ),
            TextChunk(
                chunk_id="c2",
                content="The primary data center is located in Zurich, Switzerland.",
                document_name="infra.pdf",
                page_numbers=[2],
                chunk_index=1,
            ),
        ]
        index.add_chunks(chunks, document_id="doc1")
        assert index.total_docs == 2

        # Search for exact keyword
        results = index.search("Zurich data center", top_k=2)
        assert len(results) > 0
        assert results[0][0].chunk_id == "c2"
        assert results[0][1] > 0.0

        # Search for financial term
        results_fin = index.search("$450 million", top_k=2)
        assert len(results_fin) > 0
        assert results_fin[0][0].chunk_id == "c1"

    def test_bm25_metadata_filtering(self):
        from app.bm25_retriever import BM25Index
        from app.chunking import TextChunk

        index = BM25Index()
        chunks = [
            TextChunk(chunk_id="c1", content="Cloud computing architecture", document_name="doc_a.pdf", page_numbers=[1], chunk_index=0),
            TextChunk(chunk_id="c2", content="Cloud computing security", document_name="doc_b.pdf", page_numbers=[2], chunk_index=1),
        ]
        index.add_chunk(chunks[0], document_id="id_a")
        index.add_chunk(chunks[1], document_id="id_b")

        # Filter by document_id
        res_a = index.search("cloud computing", document_id="id_a")
        assert len(res_a) == 1
        assert res_a[0][0].document_id == "id_a"

        # Filter by document_name
        res_b = index.search("cloud computing", document_name="doc_b.pdf")
        assert len(res_b) == 1
        assert res_b[0][0].document_name == "doc_b.pdf"

        # Filter by page_number
        res_p2 = index.search("cloud computing", page_number=2)
        assert len(res_p2) == 1
        assert res_p2[0][0].chunk_id == "c2"

    def test_bm25_delete(self):
        from app.bm25_retriever import BM25Index
        from app.chunking import TextChunk

        index = BM25Index()
        chunk = TextChunk(chunk_id="c1", content="Hello world", document_name="a.pdf", page_numbers=[1], chunk_index=0)
        index.add_chunk(chunk, document_id="doc1")
        assert index.total_docs == 1

        deleted = index.delete_document("doc1")
        assert deleted == 1
        assert index.total_docs == 0
        assert index.search("hello") == []


class TestReciprocalRankFusion:
    """Unit tests for RRF algorithm."""

    def test_rrf_calculation(self):
        from app.hybrid_retriever import reciprocal_rank_fusion
        from app.vector_store import SearchResult

        # Rank 1 in list 1, Rank 2 in list 2
        chunk_a = SearchResult(chunk_id="a", content="A", document_name="d.pdf", page_numbers=[1], distance=0.1)
        # Rank 2 in list 1, Rank 1 in list 2
        chunk_b = SearchResult(chunk_id="b", content="B", document_name="d.pdf", page_numbers=[1], distance=0.2)
        # Rank 3 only in list 1
        chunk_c = SearchResult(chunk_id="c", content="C", document_name="d.pdf", page_numbers=[1], distance=0.3)

        list_dense = [chunk_a, chunk_b, chunk_c]
        list_sparse = [chunk_b, chunk_a]

        fused = reciprocal_rank_fusion([list_dense, list_sparse], k=60, top_k=3)
        assert len(fused) == 3

        # Chunk A: 1/(60+1) + 1/(60+2) = 1/61 + 1/62 = 0.03252
        # Chunk B: 1/(60+2) + 1/(60+1) = 0.03252
        # Chunk C: 1/(60+3) = 0.01587
        # Both A and B should rank above C
        fused_ids = [r.chunk_id for r in fused]
        assert "c" == fused_ids[2]
        assert set(fused_ids[:2]) == {"a", "b"}
        assert fused[2].metadata["rrf_score"] < fused[0].metadata["rrf_score"]

    def test_rrf_empty_lists(self):
        from app.hybrid_retriever import reciprocal_rank_fusion
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[]]) == []


class TestQueryRewriter:
    """Unit tests for conversational query rewriting."""

    @pytest.mark.asyncio
    async def test_no_rewrite_needed_when_no_history(self):
        from app.query_rewriter import rewrite_query
        query = "Where is the primary engineering data center located?"
        rewritten, was_rewritten = await rewrite_query(query, conversation_history=[])
        assert was_rewritten is False
        assert rewritten == query

    @pytest.mark.asyncio
    async def test_rewrite_triggered_with_pronoun_and_history(self):
        from app.query_rewriter import rewrite_query
        from app.schemas import Message, Role

        history = [
            Message(role=Role.user, content="Tell me about Project Orion."),
            Message(role=Role.assistant, content="Project Orion is the enterprise agentic platform."),
        ]

        with patch("app.query_rewriter.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_result = MagicMock()
            mock_result.message.content = "Where is the primary engineering data center for Project Orion located?"
            mock_client.chat = AsyncMock(return_value=mock_result)
            mock_client_cls.return_value = mock_client

            rewritten, was_rewritten = await rewrite_query("Where is it located?", conversation_history=history)
            assert was_rewritten is True
            assert "Project Orion" in rewritten


class TestReranker:
    """Unit tests for candidate reranking."""

    def test_lexical_cross_scoring(self):
        from app.reranker import _lexical_cross_score

        # High relevance: exact matches
        score_high = _lexical_cross_score(
            query="Zurich data center",
            content="The primary engineering data center is located in Zurich, Switzerland.",
        )
        # Low relevance
        score_low = _lexical_cross_score(
            query="Zurich data center",
            content="NexusCorp achieved total revenue of $450 million in FY2024.",
        )
        assert score_high > score_low

    @pytest.mark.asyncio
    async def test_rerank_fast_method(self):
        from app.reranker import rerank_results
        from app.vector_store import SearchResult

        c1 = SearchResult(chunk_id="1", content="Financial revenue numbers for Q4", document_name="a.pdf", page_numbers=[1], distance=0.1)
        c2 = SearchResult(chunk_id="2", content="Zurich engineering data center facility", document_name="b.pdf", page_numbers=[2], distance=0.2)

        results = await rerank_results(
            query="Where is the Zurich data center?",
            candidates=[c1, c2],
            top_k=2,
            method="cross_score",
        )
        assert len(results) == 2
        # c2 should be reranked to rank 1
        assert results[0].chunk_id == "2"
        assert results[0].metadata["rerank_method"] == "cross_score"


class TestMetadataFiltering:
    """Tests for metadata filtering across vector store and hybrid retrieval."""

    def test_vector_store_metadata_filters(self, tmp_path):
        import uuid
        import app.vector_store as vs
        import app.config as cfg

        orig_dir = cfg.CHROMA_PERSIST_DIR
        orig_name = cfg.CHROMA_COLLECTION_NAME
        cfg.CHROMA_PERSIST_DIR = str(tmp_path / "chroma_meta_test")
        cfg.CHROMA_COLLECTION_NAME = f"meta_{uuid.uuid4().hex[:8]}"
        vs.reset_collection()

        try:
            chunks = [
                TextChunk(chunk_id="c1", content="Alpha document page 1", document_name="alpha.pdf", page_numbers=[1], chunk_index=0),
                TextChunk(chunk_id="c2", content="Alpha document page 2", document_name="alpha.pdf", page_numbers=[2], chunk_index=1),
                TextChunk(chunk_id="c3", content="Beta document page 1", document_name="beta.pdf", page_numbers=[1], chunk_index=0),
            ]
            vs.store_chunks(chunks, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], document_id="doc_alpha")

            # Filter by document_name
            res_alpha = vs.search_similar([1.0, 0.0, 0.0], top_k=5, document_name="alpha.pdf")
            assert all(r.document_name == "alpha.pdf" for r in res_alpha)

            # Filter by page_number
            res_p2 = vs.search_similar([1.0, 0.0, 0.0], top_k=5, page_number=2)
            assert len(res_p2) == 1
            assert res_p2[0].chunk_id == "c2"

        finally:
            vs.reset_collection()
            cfg.CHROMA_PERSIST_DIR = orig_dir
            cfg.CHROMA_COLLECTION_NAME = orig_name


class TestRetrievalEvaluator:
    """Unit tests for retrieval evaluation metrics."""

    @pytest.mark.asyncio
    async def test_evaluate_benchmark_structure(self):
        from app.retrieval_evaluator import run_retrieval_benchmark, EvaluationCase

        custom_cases = [
            EvaluationCase(
                query="Who is Elena?",
                expected_keywords=["Elena"],
                expected_page=1,
            )
        ]

        with patch("app.retrieval_evaluator.rag_search") as mock_search:
            from app.vector_store import SearchResult
            mock_search.return_value = [
                SearchResult(chunk_id="1", content="Elena is CEO", document_name="d.pdf", page_numbers=[1], distance=0.1)
            ]

            metrics, report_md = await run_retrieval_benchmark(top_k=1, custom_cases=custom_cases)
            assert len(metrics) == 4
            assert "Retrieval Benchmark Report" in report_md
            assert metrics[0].precision_at_k == 1.0
            assert metrics[0].mrr == 1.0


class TestAdvancedRAGEndpoints:
    """Endpoint tests for Phase 3 advanced parameters."""

    @patch("app.main.rag_query", new_callable=AsyncMock)
    def test_rag_query_with_advanced_options(self, mock_rq, client):
        from app.rag import RAGResponse, SourceReference
        mock_rq.return_value = RAGResponse(
            answer="The primary center is in Zurich.",
            model="llama3.2:3b",
            sources=[SourceReference(document_name="doc.pdf", page_numbers=[2], chunk_preview="Zurich", relevance_score=0.9)],
            context_chunks_used=1,
            query="Where is it located?",
            rewritten_query="Where is the data center located?",
            was_rewritten=True,
            retrieval_mode="hybrid",
            rerank_applied=True,
        )

        payload = {
            "query": "Where is it located?",
            "top_k": 3,
            "retrieval_mode": "hybrid",
            "enable_query_rewriting": True,
            "enable_reranking": True,
            "document_name": "doc.pdf",
            "page_number": 2,
            "conversation_history": [
                {"role": "user", "content": "Tell me about data center."}
            ]
        }
        response = client.post("/rag/query", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["was_rewritten"] is True
        assert data["rewritten_query"] == "Where is the data center located?"
        assert data["retrieval_mode"] == "hybrid"
        assert data["rerank_applied"] is True

    @patch("app.main.run_retrieval_benchmark", new_callable=AsyncMock)
    def test_rag_evaluate_endpoint(self, mock_bench, client):
        from app.schemas import StrategyMetrics
        mock_bench.return_value = (
            [StrategyMetrics(strategy="Hybrid", precision_at_k=0.8, recall_at_k=1.0, mrr=0.9, avg_latency_ms=12.5)],
            "### Benchmark Report"
        )
        response = client.post("/rag/evaluate?top_k=3")
        assert response.status_code == 200
        data = response.json()
        assert data["k"] == 3
        assert len(data["strategies"]) == 1
        assert "### Benchmark Report" in data["markdown_report"]


class TestPhase3AuditAndRefinements:
    """Tests added during Phase 3 technical audit and validation."""

    @pytest.mark.asyncio
    async def test_sparse_retrieval_mode(self):
        from app.bm25_retriever import get_bm25_index
        from app.chunking import TextChunk
        from app.rag import rag_search

        bm25 = get_bm25_index()
        bm25.clear()
        bm25.add_chunk(
            TextChunk(
                chunk_id="audit_c1",
                content="AES-256-GCM encryption is mandatory.",
                document_name="sec.pdf",
                page_numbers=[1],
                chunk_index=0,
            ),
            document_id="doc_sec",
        )

        results = await rag_search("AES-256-GCM", top_k=1, retrieval_mode="sparse")
        assert len(results) == 1
        assert results[0].chunk_id == "audit_c1"
        bm25.clear()

    def test_query_rewriter_identifier_preservation(self):
        from app.query_rewriter import _needs_rewriting
        from app.schemas import Message, Role

        history = [Message(role=Role.user, content="Tell me about security.")]
        # Query with specific identifier should not trigger rewriting even if short
        assert not _needs_rewriting("What is document SEC-POL-2024-V3?", history)
        assert not _needs_rewriting("What is CVE-2024-8891?", history)
        # Query with pronoun must trigger rewriting
        assert _needs_rewriting("Where is it located?", history)

    def test_bm25_sync_clears_stale_documents(self):
        from app.bm25_retriever import get_bm25_index
        from app.chunking import TextChunk
        from app.vector_store import sync_bm25_from_vector_store
        import app.vector_store as vs

        bm25 = get_bm25_index()
        # Add a stale chunk not in ChromaDB
        bm25.add_chunk(
            TextChunk(
                chunk_id="stale_ghost_chunk",
                content="Ghost text",
                document_name="ghost.pdf",
                page_numbers=[1],
                chunk_index=0,
            ),
            document_id="ghost_doc",
        )
        assert "stale_ghost_chunk" in bm25.docs

        # Now sync from vector store — it should clear the ghost chunk
        sync_bm25_from_vector_store()
        assert "stale_ghost_chunk" not in bm25.docs


class TestPhase4LangChainIntegration:
    """Unit and integration tests for Phase 4 LangChain components."""

    def test_langchain_chat_model_instantiation(self):
        from app.langchain_llm import get_chat_model, _convert_to_langchain_messages
        from app.schemas import Message, Role

        model = get_chat_model(temperature=0.0)
        assert model.model == "llama3.2:3b"
        assert model.temperature == 0.0

        history = [
            Message(role=Role.user, content="Hello"),
            Message(role=Role.assistant, content="Hi there"),
        ]
        lc_msgs = _convert_to_langchain_messages("What is Nexus AI?", history, "System prompt")
        assert len(lc_msgs) == 4
        assert lc_msgs[0].content == "System prompt"
        assert lc_msgs[1].content == "Hello"
        assert lc_msgs[2].content == "Hi there"
        assert lc_msgs[3].content == "What is Nexus AI?"

    @pytest.mark.asyncio
    async def test_langchain_embeddings_compatibility(self):
        from app.langchain_embeddings import get_langchain_embeddings, compare_embeddings

        embeddings = get_langchain_embeddings()
        assert embeddings.model == "nomic-embed-text"

        comp = await compare_embeddings("Enterprise AI test vector")
        assert comp["custom_dim"] == 768
        assert comp["langchain_dim"] == 768
        assert comp["are_compatible"] is True
        assert comp["cosine_similarity"] > 0.999

    def test_langchain_document_loader_and_splitter(self):
        from app.langchain_document_processor import load_pdf_with_langchain, split_documents_with_langchain

        docs = load_pdf_with_langchain("sample_nexuscorp_report.pdf", document_id="test_doc")
        assert len(docs) == 2
        assert docs[0].metadata["page_number"] == 1
        assert docs[0].metadata["document_name"] == "sample_nexuscorp_report.pdf"

        chunks = split_documents_with_langchain(docs, chunk_size=500, chunk_overlap=100)
        assert len(chunks) > 0
        assert chunks[0].chunk_id.startswith("test_doc::lc-chunk-")
        assert chunks[0].document_name == "sample_nexuscorp_report.pdf"

    def test_langchain_vector_store_adapter(self):
        from app.langchain_vector_store import get_langchain_vector_store, get_langchain_retriever

        store = get_langchain_vector_store()
        assert store is not None

        retriever = get_langchain_retriever(top_k=3, document_id="nexuscorp_report")
        assert retriever.search_kwargs["k"] == 3
        assert retriever.search_kwargs["filter"] == {"document_id": "nexuscorp_report"}

    @pytest.mark.asyncio
    async def test_selectable_rag_pipeline_routing(self):
        from app.rag import rag_query
        from app.schemas import Message

        # 1. Custom pipeline
        res_custom = await rag_query(
            query="Who is Elena?",
            top_k=1,
            pipeline="custom",
        )
        assert res_custom.pipeline == "custom"

        # 2. LangChain pipeline
        res_lc = await rag_query(
            query="Who is Elena?",
            top_k=1,
            pipeline="langchain",
        )
        assert res_lc.pipeline == "langchain"

    def test_api_selectable_pipeline_endpoint(self, client):
        payload_custom = {
            "query": "Who is the CEO?",
            "top_k": 2,
            "pipeline": "custom",
        }
        resp_c = client.post("/rag/query", json=payload_custom)
        assert resp_c.status_code == 200
        assert resp_c.json()["pipeline"] == "custom"

        payload_lc = {
            "query": "Who is the CEO?",
            "top_k": 2,
            "pipeline": "langchain",
        }
        resp_l = client.post("/rag/query", json=payload_lc)
        assert resp_l.status_code == 200
        assert resp_l.json()["pipeline"] == "langchain"


