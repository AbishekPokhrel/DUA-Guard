"""Clause retrieval (RAG retrieval step).

This module is GenAI component 2 in the report (embeddings / semantic
similarity + retrieval-augmented generation). It finds the clauses most
relevant to a proposed action, scoped to one dataset agreement plus one
AI policy.

Backends, in order of preference when explicitly requested:
  1. ``embeddings`` -- sentence-transformers ``all-MiniLM-L6-v2`` cosine
     similarity. Only used when the environment variable
     ``DUA_RETRIEVAL_BACKEND=embeddings`` is set AND the library is
     installed. Never downloaded silently: the model download is large.
  2. ``tfidf-sklearn`` -- scikit-learn TfidfVectorizer, when
     ``DUA_RETRIEVAL_BACKEND=sklearn`` is set and scikit-learn is installed.
  3. ``tfidf-numpy`` -- the default. A small, dependency-light TF-IDF
     cosine retriever implemented with NumPy only. This is the backend
     that ran for the evaluation in results/evaluation_results.json, and
     it is what makes the app runnable offline with no model download.

The backend actually used is always reported by ``Retriever.backend`` and
recorded in evaluation output, so results are never misattributed to a
backend that did not run.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A small stopword list keeps TF-IDF focused on content words. It is
# deliberately short: agreement language ("must", "not") carries meaning
# here, so negations are kept.
STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
        "by", "is", "are", "be", "as", "at", "from", "that", "it", "its",
        "this", "these", "those", "which", "who", "whom", "when", "where",
        "into", "over", "under", "per", "via", "may", "can", "could",
        "should", "would", "will", "shall", "than", "then", "so", "such",
        "any", "all", "each", "other", "some", "no", "nor", "but", "if",
        "about", "after", "before", "between", "during", "through", "upon",
        "was", "were", "been", "being", "has", "have", "had", "do", "does",
        "did", "i", "you", "he", "she", "we", "they", "them", "his", "her",
        "their", "our", "your", "my", "me", "him", "us",
    }
)


def _stem(token: str) -> str:
    """Very light suffix stripping so word forms match each other.

    ``uploads``/``uploading``/``upload``, ``shares``/``shared``/``sharing``,
    and ``generate``/``generates`` should retrieve the same clauses. This
    is deliberately crude (not a full Porter stemmer): it can conflate
    unrelated words, which is a documented limitation. Tokens of length
    4 or less are left unchanged.
    """
    if len(token) <= 4:
        return token
    for suffix in ("ing", "edly", "ed", "ies"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    else:
        if token.endswith("es") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    if token.endswith("i") and len(token) > 3:
        token = token[:-1] + "y"
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed, lightly stemmed."""
    return [
        _stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS
    ]


def clause_document(clause: dict[str, Any]) -> str:
    """Text indexed for a clause: title + topics + full clause text."""
    topics = " ".join(clause.get("topics", []))
    return f"{clause.get('title', '')} {topics} {clause.get('text', '')}"


class NumpyTfidfRetriever:
    """TF-IDF cosine retrieval implemented with NumPy only.

    IDF is computed over the clause set given at construction time (one
    agreement + one policy, typically 13-16 clauses). With so few
    documents, IDF is coarse -- that is a documented limitation, and it
    is one reason the full pipeline adds conservative abstention on top
    of retrieval (see classify.py).
    """

    backend = "tfidf-numpy"

    def __init__(self, clauses: list[dict[str, Any]]) -> None:
        self.clauses = list(clauses)
        documents = [tokenize(clause_document(c)) for c in self.clauses]
        vocabulary: dict[str, int] = {}
        doc_freq: dict[str, int] = {}
        for tokens in documents:
            for token in set(tokens):
                doc_freq[token] = doc_freq.get(token, 0) + 1
                if token not in vocabulary:
                    vocabulary[token] = len(vocabulary)
        self.vocabulary = vocabulary
        n_docs = max(len(documents), 1)
        # Smoothed IDF: log((N + 1) / (df + 1)) + 1, always positive.
        idf = np.zeros(len(vocabulary), dtype=float)
        for token, idx in vocabulary.items():
            idf[idx] = math.log((n_docs + 1) / (doc_freq[token] + 1)) + 1.0
        self.idf = idf
        matrix = np.zeros((len(documents), len(vocabulary)), dtype=float)
        for row, tokens in enumerate(documents):
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, count in counts.items():
                idx = vocabulary[token]
                # Sublinear term frequency: 1 + log(tf).
                matrix[row, idx] = (1.0 + math.log(count)) * idf[idx]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = matrix / norms

    def _query_vector(self, query: str) -> np.ndarray:
        vector = np.zeros(len(self.vocabulary), dtype=float)
        counts: dict[str, int] = {}
        for token in tokenize(query):
            counts[token] = counts.get(token, 0) + 1
        for token, count in counts.items():
            idx = self.vocabulary.get(token)
            if idx is not None:
                vector[idx] = (1.0 + math.log(count)) * self.idf[idx]
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[dict[str, Any], float]]:
        """Return ``[(clause, cosine_similarity)]`` best-first."""
        if not self.clauses:
            return []
        query_vector = self._query_vector(query)
        scores = self.matrix @ query_vector
        order = np.argsort(-scores)[: max(top_k, 1)]
        return [(self.clauses[int(i)], float(scores[int(i)])) for i in order]


class SklearnTfidfRetriever:
    """TF-IDF retrieval via scikit-learn, when available and requested."""

    backend = "tfidf-sklearn"

    def __init__(self, clauses: list[dict[str, Any]]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        self.clauses = list(clauses)
        self._cosine_similarity = cosine_similarity
        self._vectorizer = TfidfVectorizer(
            lowercase=True, token_pattern=r"[a-z0-9]+", stop_words="english",
            sublinear_tf=True,
        )
        documents = [clause_document(c) for c in self.clauses]
        self._matrix = self._vectorizer.fit_transform(documents)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[dict[str, Any], float]]:
        import numpy as np  # local import keeps the module importable without sklearn

        query_vector = self._vectorizer.transform([query])
        scores = self._cosine_similarity(query_vector, self._matrix)[0]
        order = np.argsort(-scores)[: max(top_k, 1)]
        return [(self.clauses[int(i)], float(scores[int(i)])) for i in order]


class EmbeddingRetriever:
    """Dense retrieval via sentence-transformers, when available/requested."""

    backend = "embeddings-all-MiniLM-L6-v2"

    def __init__(self, clauses: list[dict[str, Any]]) -> None:
        from sentence_transformers import SentenceTransformer

        self.clauses = list(clauses)
        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        documents = [clause_document(c) for c in self.clauses]
        embeddings = self._model.encode(documents, normalize_embeddings=True)
        self._matrix = np.asarray(embeddings, dtype=float)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[dict[str, Any], float]]:
        query_vector = np.asarray(
            self._model.encode([query], normalize_embeddings=True)[0], dtype=float
        )
        scores = self._matrix @ query_vector
        order = np.argsort(-scores)[: max(top_k, 1)]
        return [(self.clauses[int(i)], float(scores[int(i)])) for i in order]


def build_retriever(
    clauses: list[dict[str, Any]], backend: str | None = None
) -> Any:
    """Build a retriever, falling back to NumPy TF-IDF when needed.

    ``backend`` may be ``"embeddings"``, ``"sklearn"``, ``"numpy"``, or
    None (read ``DUA_RETRIEVAL_BACKEND``, default ``"numpy"``). If the
    requested backend cannot be constructed, the NumPy TF-IDF retriever
    is used instead and the substitution is visible via ``.backend``.
    """
    requested = (backend or os.environ.get("DUA_RETRIEVAL_BACKEND", "numpy")).lower()
    if requested in ("embeddings", "embedding", "sentence-transformers", "st"):
        try:
            return EmbeddingRetriever(clauses)
        except Exception:
            return NumpyTfidfRetriever(clauses)
    if requested in ("sklearn", "scikit-learn", "tfidf-sklearn"):
        try:
            return SklearnTfidfRetriever(clauses)
        except Exception:
            return NumpyTfidfRetriever(clauses)
    return NumpyTfidfRetriever(clauses)
