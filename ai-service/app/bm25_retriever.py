"""
BM25 Keyword Retriever module.

Implements the BM25Okapi ranking function from scratch for sparse lexical retrieval.
Complements dense vector embeddings by providing exact term, keyword, and identifier
matching without requiring external Java/Lucene or heavy dependencies.

Mathematical formulation (BM25Okapi):
--------------------------------------
Given a query Q with terms q_1, q_2, ... q_n and document D:
    Score(D, Q) = sum_{q in Q} IDF(q) * [ f(q, D) * (k1 + 1) ] / [ f(q, D) + k1 * (1 - b + b * (|D| / avgdl)) ]

Where:
    IDF(q) = ln( (N - n(q) + 0.5) / (n(q) + 0.5) + 1.0 )
    f(q, D) = frequency of term q in document D
    |D|     = length of document D in tokens
    avgdl   = average document length across the corpus
    k1      = term frequency saturation parameter (default: 1.5)
    b       = length normalization parameter (default: 0.75)
    N       = total number of documents in corpus
    n(q)    = number of documents containing term q
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from app.chunking import TextChunk

logger = logging.getLogger(__name__)

# Basic English stop words to filter out non-informative frequent tokens
_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}

_WORD_PATTERN = re.compile(r"\b[a-zA-Z0-9_\$][a-zA-Z0-9_\$\-\.]*\b")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """
    Tokenize text into lowercase alphanumeric words, keeping tokens like
    $450, iso-27001, fy2024, q3 intact.
    """
    tokens = [m.group(0).lower() for m in _WORD_PATTERN.finditer(text)]
    if remove_stopwords:
        filtered = [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]
        # If removing stop words eliminates all tokens (e.g. "what is that"),
        # fall back to all extracted tokens to avoid empty token lists
        return filtered if filtered else tokens
    return tokens


@dataclass
class IndexedDocument:
    """Internal representation of a chunk indexed in BM25."""
    chunk_id: str
    content: str
    document_id: str
    document_name: str
    page_numbers: list[int]
    chunk_index: int
    user_id: str = "global"
    metadata: dict = field(default_factory=dict)
    tokens: list[str] = field(default_factory=list)
    term_frequencies: Counter = field(default_factory=Counter)
    length: int = 0


class BM25Index:
    """
    In-memory BM25Okapi index with metadata filtering.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: dict[str, IndexedDocument] = {}  # chunk_id -> IndexedDocument
        self.doc_freqs: dict[str, int] = defaultdict(int)  # term -> count of docs
        self.total_docs: int = 0
        self.avgdl: float = 0.0
        self._total_length: int = 0

    def clear(self) -> None:
        """Clear all indexed documents."""
        self.docs.clear()
        self.doc_freqs.clear()
        self.total_docs = 0
        self.avgdl = 0.0
        self._total_length = 0

    def add_chunk(self, chunk: TextChunk, document_id: str, user_id: str | None = None) -> None:
        """Index a single text chunk."""
        # If already present, remove first
        if chunk.chunk_id in self.docs:
            self.remove_chunk(chunk.chunk_id)

        tokens = tokenize(chunk.content)
        tf = Counter(tokens)
        doc_len = len(tokens)

        # Update document frequencies
        for term in tf.keys():
            self.doc_freqs[term] += 1

        effective_user = user_id or (chunk.metadata or {}).get("user_id") or "global"
        self.docs[chunk.chunk_id] = IndexedDocument(
            chunk_id=chunk.chunk_id,
            content=chunk.content,
            document_id=document_id,
            document_name=chunk.document_name,
            page_numbers=chunk.page_numbers,
            chunk_index=chunk.chunk_index,
            user_id=effective_user,
            metadata=chunk.metadata,
            tokens=tokens,
            term_frequencies=tf,
            length=doc_len,
        )

        self.total_docs = len(self.docs)
        self._total_length += doc_len
        self.avgdl = self._total_length / self.total_docs if self.total_docs > 0 else 0.0

    def add_chunks(self, chunks: list[TextChunk], document_id: str, user_id: str | None = None) -> int:
        """Index multiple text chunks."""
        for chunk in chunks:
            self.add_chunk(chunk, document_id, user_id=user_id)
        return len(chunks)

    def remove_chunk(self, chunk_id: str) -> bool:
        """Remove a single chunk from the index."""
        if chunk_id not in self.docs:
            return False

        doc = self.docs.pop(chunk_id)
        for term in doc.term_frequencies.keys():
            self.doc_freqs[term] -= 1
            if self.doc_freqs[term] <= 0:
                del self.doc_freqs[term]

        self.total_docs = len(self.docs)
        self._total_length -= doc.length
        self.avgdl = self._total_length / self.total_docs if self.total_docs > 0 else 0.0
        return True

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks belonging to a document_id."""
        to_delete = [
            cid for cid, d in self.docs.items()
            if d.document_id == document_id
        ]
        for cid in to_delete:
            self.remove_chunk(cid)
        return len(to_delete)

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
        document_name: str | None = None,
        page_number: int | None = None,
        user_id: str | None = None,
    ) -> list[tuple[IndexedDocument, float]]:
        """
        Search documents using BM25Okapi scoring with optional metadata filters.

        Returns
        -------
        list[tuple[IndexedDocument, float]]
            List of (document, bm25_score) tuples sorted by descending score.
        """
        if self.total_docs == 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # Filter candidate documents
        candidates = self.docs.values()
        if user_id is not None:
            candidates = [d for d in candidates if d.user_id == user_id]
        if document_id is not None:
            candidates = [d for d in candidates if d.document_id == document_id]
        if document_name is not None:
            candidates = [d for d in candidates if d.document_name == document_name]
        if page_number is not None:
            candidates = [d for d in candidates if page_number in d.page_numbers]

        if not candidates:
            return []

        scores: list[tuple[IndexedDocument, float]] = []
        for doc in candidates:
            score = 0.0
            for q_term in query_tokens:
                if q_term not in doc.term_frequencies:
                    continue

                # Document frequency of term
                n_q = self.doc_freqs.get(q_term, 0)
                # BM25 standard smoothed IDF
                idf = math.log((self.total_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)

                tf = doc.term_frequencies[q_term]
                len_norm = 1.0 - self.b + self.b * (doc.length / self.avgdl if self.avgdl > 0 else 1.0)
                term_score = idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * len_norm)
                score += term_score

            if score > 0.0:
                scores.append((doc, score))

        # Sort descending by BM25 score
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# Global singleton instance
_bm25_index = BM25Index()


def get_bm25_index() -> BM25Index:
    """Return the global BM25 index instance."""
    return _bm25_index
