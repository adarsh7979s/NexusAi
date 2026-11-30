"""
Configuration module for Nexus AI.

Keeps all configuration values in one place, loaded from environment
variables with sensible defaults. This makes it easy to change settings
without touching business logic.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if present (for local development)
load_dotenv()


# ---------------------------------------------------------------------------
# Ollama Configuration
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# Timeout in seconds for Ollama HTTP requests
OLLAMA_TIMEOUT: float = float(os.getenv("OLLAMA_TIMEOUT", "120"))

# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------
DEFAULT_SYSTEM_PROMPT: str = os.getenv(
    "NEXUS_SYSTEM_PROMPT",
    (
        "You are Nexus AI, an enterprise knowledge assistant. "
        "Provide clear, accurate and helpful responses. "
        "Do not pretend to have access to documents or information "
        "that have not been provided."
    ),
)

RAG_SYSTEM_PROMPT: str = os.getenv(
    "NEXUS_RAG_SYSTEM_PROMPT",
    (
        "You are Nexus AI, an enterprise knowledge assistant. "
        "Answer the user's question using ONLY the context provided below. "
        "Follow these rules strictly:\n"
        "1. Base your answer exclusively on the provided context.\n"
        "2. Do NOT invent or assume facts that are not in the context.\n"
        "3. If the answer is not in the context, say clearly: "
        "'I could not find the answer in the provided documents.'\n"
        "4. When you use information from the context, cite the source "
        "document name and page number in parentheses, e.g. (Document: report.pdf, Page: 3).\n"
        "5. If you are uncertain, say so explicitly.\n"
        "6. Be concise and accurate."
    ),
)

# ---------------------------------------------------------------------------
# Application Settings
# ---------------------------------------------------------------------------
APP_TITLE: str = "Nexus AI"
APP_DESCRIPTION: str = "Enterprise Knowledge & Agentic AI Assistant"
APP_VERSION: str = "0.2.0"

# ---------------------------------------------------------------------------
# File Upload Settings
# ---------------------------------------------------------------------------
# Base directory for uploaded documents
UPLOAD_DIR: Path = Path(
    os.getenv("NEXUS_UPLOAD_DIR", str(Path(__file__).parent.parent / "uploads"))
)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE_MB: int = int(os.getenv("NEXUS_MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024

ALLOWED_EXTENSIONS: set[str] = {".pdf"}

# ---------------------------------------------------------------------------
# Chunking Settings
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = int(os.getenv("NEXUS_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("NEXUS_CHUNK_OVERLAP", "200"))

# ---------------------------------------------------------------------------
# ChromaDB Settings
# ---------------------------------------------------------------------------
CHROMA_PERSIST_DIR: str = os.getenv(
    "NEXUS_CHROMA_DIR", str(Path(__file__).parent.parent / "chroma_data")
)
CHROMA_COLLECTION_NAME: str = os.getenv("NEXUS_CHROMA_COLLECTION", "nexus_documents")

# ---------------------------------------------------------------------------
# RAG Settings
# ---------------------------------------------------------------------------
RAG_TOP_K: int = int(os.getenv("NEXUS_RAG_TOP_K", "5"))
RAG_PIPELINE: str = os.getenv("NEXUS_RAG_PIPELINE", "custom")  # "custom" or "langchain"

# ---------------------------------------------------------------------------
# Agent / LangGraph Checkpoint Settings (Phase 5.1 SQLite Persistence)
# ---------------------------------------------------------------------------
AGENT_SQLITE_DB: str = os.getenv(
    "NEXUS_AGENT_SQLITE_DB",
    str(Path(__file__).parent.parent / "agent_checkpoints.db"),
)
