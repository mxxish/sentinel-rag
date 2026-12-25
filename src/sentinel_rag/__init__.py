"""Sentinel RAG: Local Hybrid Retrieval-Augmented Generation engine & eval bench."""

from .chunker import Document, Chunk, chunk_text, load_directory, load_file
from .retrieval import BM25Index, TfidfVectorIndex, HybridRetriever, SearchResult
from .synthesizer import synthesize_extractive, generate_answer
from .evaluator import EvalCase, EvalReport, evaluate_retriever

__version__ = "1.0.0"

__all__ = [
    "Document",
    "Chunk",
    "chunk_text",
    "load_file",
    "load_directory",
    "BM25Index",
    "TfidfVectorIndex",
    "HybridRetriever",
    "SearchResult",
    "synthesize_extractive",
    "generate_answer",
    "EvalCase",
    "EvalReport",
    "evaluate_retriever",
]
