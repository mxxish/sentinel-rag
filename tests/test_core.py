from pathlib import Path

import pytest
from sentinel_rag.chunker import Document, chunk_text, load_directory, load_file, parse_document_bytes, strip_html
from sentinel_rag.evaluator import evaluate_retriever, load_eval_cases
from sentinel_rag.retrieval import HybridRetriever


def test_strip_html_removes_scripts_and_tags():
    raw = "<html><head><style>body{}</style><script>alert(1)</script></head><body><h1>Hello</h1><p>World &amp; AI</p></body></html>"
    assert strip_html(raw) == "Hello\n\nWorld & AI"


def test_chunk_text_overlap_and_validation():
    text = ("Paragraph one explains BM25 ranking thoroughly. " * 12) + "\n\n" + ("Paragraph two explains TF-IDF cosine vectors. " * 12)
    doc = Document(doc_id="abc123", source="test.md", text=text)
    chunks = chunk_text(doc, chunk_size=220, chunk_overlap=50)
    assert len(chunks) >= 3
    assert all(c.doc_id == "abc123" for c in chunks)
    with pytest.raises(ValueError):
        chunk_text(doc, chunk_size=20, chunk_overlap=5)
    with pytest.raises(ValueError):
        chunk_text(doc, chunk_size=100, chunk_overlap=100)


def test_path_traversal_guard(tmp_path: Path):
    base = tmp_path / "docs"
    base.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    with pytest.raises(ValueError):
        load_file(base / ".." / "secret.txt", base_dir=base)


def test_parse_document_rejects_disallowed_extension():
    with pytest.raises(ValueError):
        parse_document_bytes("malware.exe", b"MZ")


def test_hybrid_retrieval_save_load_and_dedup(tmp_path: Path):
    docs = load_directory(Path("sample_data"))
    retriever = HybridRetriever()
    first = retriever.add_documents(docs, chunk_size=400, chunk_overlap=80)
    second = retriever.add_documents(docs, chunk_size=400, chunk_overlap=80)
    assert first > 0
    assert second == 0

    hits = retriever.search("Reciprocal Rank Fusion BM25", top_k=3, mode="hybrid")
    assert hits and hits[0].chunk.source == "hybrid_retrieval.md"

    idx_path = tmp_path / "index.json"
    retriever.save(idx_path)
    loaded = HybridRetriever.load(idx_path)
    assert len(loaded.chunks) == len(retriever.chunks)
    loaded_hits = loaded.search("clickjacking headers", top_k=2, mode="hybrid")
    assert loaded_hits[0].chunk.source == "api_security.md"


def test_evaluation_harness_all_modes():
    docs = load_directory(Path("sample_data"))
    retriever = HybridRetriever()
    retriever.add_documents(docs, chunk_size=600, chunk_overlap=120)
    cases = load_eval_cases(Path("benchmarks/eval_set.json"))
    for mode in ("bm25", "vector", "hybrid"):
        rep = evaluate_retriever(retriever, cases, k=3, mode=mode)
        assert rep.total_cases == 5
        assert rep.hit_rate_at_k >= 0.8
        assert 0.0 <= rep.mrr <= 1.0
        assert 0.0 <= rep.ndcg_at_k <= 1.0
        assert rep.avg_faithfulness > 0.5
