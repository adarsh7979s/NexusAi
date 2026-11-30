# RAG Architecture — Nexus AI

## What is RAG?

**Retrieval Augmented Generation (RAG)** is a technique that improves LLM responses by providing relevant information retrieved from your own documents as context. Instead of relying solely on what the model learned during training, RAG fetches the most relevant pieces of your data and includes them in the prompt.

```
                                     RAG Pipeline
┌──────────┐    ┌───────────┐    ┌──────────────┐    ┌────────────┐    ┌──────────┐
│  Upload   │───▶│  Extract  │───▶│    Chunk     │───▶│   Embed    │───▶│  Store   │
│   PDF     │    │   Text    │    │    Text      │    │  (Ollama)  │    │ (Chroma) │
└──────────┘    └───────────┘    └──────────────┘    └────────────┘    └──────────┘

┌──────────┐    ┌───────────┐    ┌──────────────┐    ┌────────────┐    ┌──────────┐
│  User    │───▶│  Embed    │───▶│   Search     │───▶│  Build     │───▶│ Generate │
│  Query   │    │  Query    │    │   ChromaDB   │    │  Prompt    │    │  Answer  │
└──────────┘    └───────────┘    └──────────────┘    └────────────┘    └──────────┘
```

---

## Why is RAG Needed?

LLMs have two fundamental limitations:

1. **Knowledge cutoff** — they only know what was in their training data, which has a fixed date.
2. **No access to private data** — they cannot see your internal documents, reports, or databases.

RAG solves both problems by dynamically retrieving relevant information from your documents and injecting it into the prompt. The LLM then generates an answer grounded in your actual data.

**Without RAG:** "What does our Q3 report say about revenue?" → The model guesses or hallucinates.

**With RAG:** The system retrieves the relevant paragraphs from your Q3 report and provides them as context → The model answers accurately with citations.

---

## Document Ingestion

When a user uploads a PDF, it goes through this pipeline:

### 1. Text Extraction (`document_processor.py`)

We use `pypdf` to extract text from each page of the PDF. Each page produces a `PageText` object with:
- **page_number** — 1-based page index
- **content** — the extracted text

This preserves page-level granularity so we can cite exact pages later.

**Limitations:** Image-only PDFs (scanned documents) will produce empty text. OCR support can be added in a future phase.

### 2. Text Chunking (`chunking.py`)

#### Why Chunk?

Embedding models produce a **single vector** for each input text. If we embedded an entire 50-page document as one vector:

- The vector would be a vague average of all topics — similarity search would miss specific paragraphs.
- Sending the full document as context would overflow the LLM's context window.
- A small relevant paragraph would be diluted by surrounding unrelated text.

**Chunking** breaks documents into small, focused segments so each one can be precisely matched to a user's question.

#### How It Works

```
Document: "Machine learning is... [page 1] ... Neural networks... [page 2] ..."

                    chunk_size=1000, overlap=200

Chunk 0: "Machine learning is a subset of artificial intelligence..."
         [pages: 1]  |  characters: 980

Chunk 1: "...intelligence. It allows systems to learn from data..."
         [pages: 1, 2]  |  characters: 950   ← 200 chars overlap with Chunk 0

Chunk 2: "...Neural networks have revolutionized deep learning..."
         [pages: 2]  |  characters: 870
```

- **chunk_size** (default: 1000 chars) — target maximum size per chunk.
- **chunk_overlap** (default: 200 chars) — repeated text between chunks to prevent losing context at boundaries.
- Splits happen at **sentence boundaries** when possible, not mid-word.
- Each chunk carries **document name** and **page numbers** for citations.

### 3. Embedding Generation (`embeddings.py`)

Each text chunk is converted into a **vector** (a list of numbers) that captures its semantic meaning.

We use `nomic-embed-text` running locally through Ollama. This model produces 768-dimensional vectors.

**Key property:** Similar texts produce similar vectors. So "What is machine learning?" will have a vector close to a chunk about machine learning, even if they don't share exact words.

```
"Machine learning is a subset of AI"  →  [0.12, -0.34, 0.56, ...]  (768 numbers)
"What is ML?"                          →  [0.11, -0.33, 0.55, ...]  (similar!)
"Cooking pasta requires water"         →  [0.89, 0.23, -0.67, ...]  (very different)
```

### 4. Vector Storage (`vector_store.py`)

Embeddings and their metadata are stored in **ChromaDB**, a local vector database.

For each chunk, we store:
- **embedding** — the 768-dim vector
- **document text** — the original chunk content
- **metadata** — document name, page numbers, chunk index, document ID

ChromaDB persists to disk (`chroma_data/` directory) so data survives server restarts.

---

## Retrieval (Similarity Search)

When a user asks a question:

1. The question is embedded using the same model (`nomic-embed-text`).
2. ChromaDB finds the **top-k** chunks whose vectors are closest to the query vector.
3. We use **cosine similarity** — it measures the angle between vectors, ignoring their magnitude.

```
Query: "How does machine learning work?"
  ↓ embed
Query vector: [0.11, -0.33, 0.55, ...]
  ↓ cosine similarity search
Results:
  1. "Machine learning is a subset of AI..."        distance: 0.12  ← most relevant
  2. "Deep learning uses neural networks..."         distance: 0.25
  3. "Natural language processing enables..."        distance: 0.45
  4. "Cooking pasta requires boiling water"          distance: 0.89  ← least relevant
```

The `top_k` parameter (default: 5) controls how many chunks are returned.

---

## Context Injection & Generation

The retrieved chunks are formatted into a **context block** and injected into the LLM prompt:

```
System: You are Nexus AI... Answer using ONLY the context provided...

User:
CONTEXT:
[Source 1] Document: report.pdf | Pages: 3, 4
Machine learning is a subset of artificial intelligence...

[Source 2] Document: report.pdf | Pages: 7
Deep learning uses neural networks with many layers...

---

QUESTION: How does machine learning work?
```

The LLM then generates an answer grounded in the provided context, with instructions to:
- **Only use the provided context** — no inventing facts.
- **Cite sources** — mention document name and page numbers.
- **Admit uncertainty** — say clearly when the answer isn't in the documents.

---

## Limitations & Hallucination Risks

### Current Limitations

1. **PDF text only** — image-only (scanned) PDFs produce no text. OCR is not yet implemented.
2. **No semantic chunking** — chunks split by character count, not by topic. A future improvement could use topic-aware boundaries.
3. **Single embedding model** — `nomic-embed-text` is good but not specialized for every domain.
4. **No re-ranking** — results are ranked only by cosine similarity. A cross-encoder re-ranker could improve precision.
5. **No hybrid search** — we only use semantic (vector) search, not keyword search. Some queries work better with exact keyword matching.

### Hallucination Risks

Even with RAG, hallucination can still occur:

- **Insufficient context** — if the retrieved chunks don't contain the answer, the LLM may guess anyway despite instructions not to.
- **Misinterpretation** — the LLM may misread or combine retrieved facts incorrectly.
- **Confident wrong answers** — small models (3B parameters) are more prone to confidently stating incorrect information.

**Mitigation strategies used:**
- Strict system prompt instructing the model to only use provided context.
- Clear "not found" response when no documents are retrieved.
- Source citations so users can verify answers against original documents.
- The `/rag/search` endpoint lets users inspect what was actually retrieved.

### Implemented in Phase 3 (Advanced RAG)

Phase 3 implements key enhancements over baseline RAG:
- **Hybrid search** (dense ChromaDB vector embeddings + sparse BM25Okapi keywords)
- **Reciprocal Rank Fusion (RRF)** for rank-based score fusion
- **Conversational Query Rewriting** with local Llama 3.2 3B
- **Post-retrieval Reranking** for high precision top-1 scoring
- **Metadata filtering** by document ID, document name, and page number
- **Empirical IR Evaluation** (Precision@K, Recall@K, MRR)

For detailed mathematical formulations and architecture diagrams, see [ADVANCED_RAG.md](ADVANCED_RAG.md).

### Future Roadmap (Phase 4+)

- Multi-document comparative analysis
- OCR for scanned and image-only PDFs
- DOCX and TXT format support
- LangChain / LangGraph agentic workflows
