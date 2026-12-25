"""Hybrid retrieval combining BM25Okapi and TF-IDF cosine vectors with RRF fusion."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunker import Chunk, Document, chunk_text

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:['\-_][a-zA-Z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of",
        "in", "on", "to", "with", "at", "by", "from", "as", "is", "are", "was",
        "were", "be", "been", "being", "it", "this", "that", "these", "those",
        "can", "will", "would", "should", "could", "into", "about", "over", "after",
    }
)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenizer with optional stopword filtering."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if remove_stopwords:
        filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
        return filtered if filtered else tokens
    return tokens


@dataclass(frozen=True)
class SearchResult:
    """Ranked retrieval hit with per-channel score diagnostics."""

    chunk: Chunk
    score: float
    rank: int
    bm25_score: float = 0.0
    vector_score: float = 0.0
    mode: str = "hybrid"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "source": self.chunk.source,
            "text": self.chunk.text,
            "rank": self.rank,
            "score": round(self.score, 6),
            "bm25_score": round(self.bm25_score, 6),
            "vector_score": round(self.vector_score, 6),
            "mode": self.mode,
            "metadata": self.chunk.metadata,
        }


class BM25Index:
    """Pure-Python BM25Okapi lexical retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._n_docs: int = 0

    def fit(self, texts: list[str]) -> None:
        self._doc_freqs = []
        self._doc_lengths = []
        df: Counter[str] = Counter()

        for text in texts:
            tokens = tokenize(text)
            counts = Counter(tokens)
            self._doc_freqs.append(counts)
            self._doc_lengths.append(len(tokens))
            for term in counts:
                df[term] += 1

        self._n_docs = len(texts)
        self._avgdl = sum(self._doc_lengths) / self._n_docs if self._n_docs else 0.0
        self._idf = {
            term: math.log(1.0 + (self._n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        if not self._n_docs or self._avgdl == 0:
            return [0.0] * self._n_docs

        q_tokens = tokenize(query)
        if not q_tokens:
            return [0.0] * self._n_docs

        scores = [0.0] * self._n_docs
        for term in q_tokens:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, counts in enumerate(self._doc_freqs):
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lengths[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class TfidfVectorIndex:
    """Sparse L2-normalized TF-IDF vector index with cosine similarity."""

    def __init__(self) -> None:
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []

    def _vectorize_counts(self, counts: Counter[str]) -> dict[str, float]:
        vec: dict[str, float] = {}
        for term, tf in counts.items():
            idf = self._idf.get(term)
            if idf is not None:
                vec[term] = (1.0 + math.log(tf)) * idf
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            for term in vec:
                vec[term] /= norm
        return vec

    def fit(self, texts: list[str]) -> None:
        tokenized = [Counter(tokenize(t)) for t in texts]
        n_docs = len(texts)
        df: Counter[str] = Counter()
        for counts in tokenized:
            for term in counts:
                df[term] += 1
        self._idf = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self._vectors = [self._vectorize_counts(counts) for counts in tokenized]

    def score_all(self, query: str) -> list[float]:
        if not self._vectors:
            return []
        q_counts = Counter(tokenize(query))
        q_vec = self._vectorize_counts(q_counts)
        if not q_vec:
            return [0.0] * len(self._vectors)

        scores: list[float] = []
        for doc_vec in self._vectors:
            if len(q_vec) <= len(doc_vec):
                dot = sum(weight * doc_vec.get(term, 0.0) for term, weight in q_vec.items())
            else:
                dot = sum(weight * q_vec.get(term, 0.0) for term, weight in doc_vec.items())
            scores.append(dot)
        return scores


class HybridRetriever:
    """Combines BM25 and TF-IDF cosine retrieval via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, rrf_k: int = 60, bm25_weight: float = 0.55, vector_weight: float = 0.45) -> None:
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.chunks: list[Chunk] = []
        self._bm25 = BM25Index()
        self._vector = TfidfVectorIndex()

    def _rebuild_indexes(self) -> None:
        texts = [c.text for c in self.chunks]
        self._bm25.fit(texts)
        self._vector.fit(texts)

    def add_chunks(self, new_chunks: list[Chunk], deduplicate: bool = True) -> int:
        if not new_chunks:
            return 0
        existing_ids = {c.chunk_id for c in self.chunks} if deduplicate else set()
        added = 0
        for chunk in new_chunks:
            if chunk.chunk_id in existing_ids:
                continue
            self.chunks.append(chunk)
            existing_ids.add(chunk.chunk_id)
            added += 1
        if added:
            self._rebuild_indexes()
        return added

    def add_documents(
        self,
        documents: list[Document],
        chunk_size: int = 600,
        chunk_overlap: int = 120,
    ) -> int:
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(chunk_text(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
        return self.add_chunks(all_chunks)

    def remove_document(self, doc_id: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        removed = before - len(self.chunks)
        if removed:
            self._rebuild_indexes()
        return removed

    def clear(self) -> None:
        self.chunks.clear()
        self._rebuild_indexes()

    def list_documents(self) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        for chunk in self.chunks:
            entry = grouped.setdefault(
                chunk.doc_id,
                {
                    "doc_id": chunk.doc_id,
                    "source": chunk.source,
                    "chunk_count": 0,
                    "total_chars": 0,
                    "metadata": chunk.metadata,
                },
            )
            entry["chunk_count"] += 1
            entry["total_chars"] += len(chunk.text)
        return sorted(grouped.values(), key=lambda x: x["source"])

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[SearchResult]:
        if mode not in {"hybrid", "bm25", "vector"}:
            raise ValueError(f"Invalid mode '{mode}'. Choose from: hybrid, bm25, vector.")
        if not query.strip() or not self.chunks:
            return []

        bm25_scores = self._bm25.score_all(query)
        vec_scores = self._vector.score_all(query)
        n = len(self.chunks)

        if mode == "bm25":
            order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
            final_scores = bm25_scores
        elif mode == "vector":
            order = sorted(range(n), key=lambda i: vec_scores[i], reverse=True)
            final_scores = vec_scores
        else:
            bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
            vec_order = sorted(range(n), key=lambda i: vec_scores[i], reverse=True)
            bm25_rank = {idx: r for r, idx in enumerate(bm25_order, start=1)}
            vec_rank = {idx: r for r, idx in enumerate(vec_order, start=1)}
            final_scores = [0.0] * n
            for i in range(n):
                if bm25_scores[i] == 0.0 and vec_scores[i] == 0.0:
                    continue
                b_term = (self.bm25_weight / (self.rrf_k + bm25_rank[i])) if bm25_scores[i] > 0 else 0.0
                v_term = (self.vector_weight / (self.rrf_k + vec_rank[i])) if vec_scores[i] > 0 else 0.0
                final_scores[i] = b_term + v_term
            order = sorted(range(n), key=lambda i: final_scores[i], reverse=True)

        results: list[SearchResult] = []
        for idx in order[: max(1, top_k)]:
            if final_scores[idx] <= 0.0:
                continue
            results.append(
                SearchResult(
                    chunk=self.chunks[idx],
                    score=final_scores[idx],
                    rank=len(results) + 1,
                    bm25_score=bm25_scores[idx],
                    vector_score=vec_scores[idx],
                    mode=mode,
                )
            )
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "rrf_k": self.rrf_k,
            "bm25_weight": self.bm25_weight,
            "vector_weight": self.vector_weight,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> "HybridRetriever":
        if not path.is_file():
            return cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        retriever = cls(
            rrf_k=int(payload.get("rrf_k", 60)),
            bm25_weight=float(payload.get("bm25_weight", 0.55)),
            vector_weight=float(payload.get("vector_weight", 0.45)),
        )
        chunks = [Chunk.from_dict(item) for item in payload.get("chunks", [])]
        retriever.add_chunks(chunks, deduplicate=False)
        return retriever
