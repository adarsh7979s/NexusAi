"""
LangChain RAG Pipeline module.

Implements Retrieval Augmented Generation using LangChain Expression Language (LCEL):
1. VectorStoreRetriever via LangChain Chroma adapter.
2. ChatPromptTemplate with system instructions and contextual variables.
3. ChatOllama generation running locally.
4. StrOutputParser for answer text extraction.
5. Structured source citation tracking matching Nexus AI provenance contracts.
"""

from __future__ import annotations

import logging
from typing import Sequence

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from app.config import OLLAMA_MODEL, RAG_SYSTEM_PROMPT, RAG_TOP_K
from app.langchain_llm import get_chat_model
from app.langchain_vector_store import get_langchain_retriever, langchain_similarity_search
from app.rag import RAGResponse, SourceReference
from app.schemas import Message

logger = logging.getLogger(__name__)


def _format_docs_for_prompt(docs: list) -> str:
    """Format retrieved documents into a labeled context block."""
    if not docs:
        return "No relevant documents were found."

    sections: list[str] = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        doc_name = meta.get("document_name", "unknown")
        pages = meta.get("page_numbers", meta.get("page", ""))
        sections.append(
            f"[Source {i}] Document: {doc_name} | Page(s): {pages}\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(sections)


async def langchain_rag_query(
    query: str,
    top_k: int | None = None,
    document_id: str | None = None,
    document_name: str | None = None,
    page_number: int | None = None,
    conversation_history: Sequence[Message] | None = None,
    model: str | None = None,
    temperature: float = 0.0,
) -> RAGResponse:
    """
    Execute complete RAG pipeline using LangChain LCEL components.

    Returns a Nexus AI RAGResponse object containing answer, sources, and metadata.
    """
    k = top_k or RAG_TOP_K
    target_model = model or OLLAMA_MODEL

    # 1. Retrieve candidates using LangChain Chroma adapter
    results = await langchain_similarity_search(
        query=query,
        top_k=k,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
    )

    if not results:
        return RAGResponse(
            answer="I could not find any relevant information in the uploaded documents. "
                   "Please make sure documents have been uploaded before asking questions.",
            model=target_model,
            sources=[],
            context_chunks_used=0,
            query=query,
            rewritten_query=None,
            was_rewritten=False,
            retrieval_mode="dense",
            rerank_applied=False,
        )

    # 2. Build context block
    sections: list[str] = []
    for i, r in enumerate(results, 1):
        pages = ", ".join(str(p) for p in r.page_numbers)
        sections.append(
            f"[Source {i}] Document: {r.document_name} | Pages: {pages}\n"
            f"{r.content}"
        )
    context_str = "\n\n---\n\n".join(sections)

    # 3. Assemble LCEL chain with ChatPromptTemplate
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "CONTEXT:\n{context}\n\n---\n\nQUESTION: {question}"),
    ])

    llm = get_chat_model(model=target_model, temperature=temperature)
    rag_chain = prompt_template | llm | StrOutputParser()

    # 4. Generate answer via LCEL chain invocation
    try:
        answer_text = await rag_chain.ainvoke({
            "context": context_str,
            "question": query,
        })
    except Exception as exc:
        logger.error("LangChain RAG generation error: %s", exc)
        raise RuntimeError(f"LangChain RAG pipeline failed: {exc}") from exc

    # 5. Extract sources
    sources: list[SourceReference] = []
    seen = set()
    for r in results:
        key = (r.document_name, tuple(r.page_numbers))
        if key in seen:
            continue
        seen.add(key)
        sources.append(SourceReference(
            document_name=r.document_name,
            page_numbers=r.page_numbers,
            chunk_preview=r.content[:200] + "..." if len(r.content) > 200 else r.content,
            relevance_score=round(1.0 - r.distance, 4),
        ))

    return RAGResponse(
        answer=answer_text.strip(),
        model=target_model,
        sources=sources,
        context_chunks_used=len(results),
        query=query,
        rewritten_query=None,
        was_rewritten=False,
        retrieval_mode="dense",
        rerank_applied=False,
    )
