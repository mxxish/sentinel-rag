from pathlib import Path

from fastapi.testclient import TestClient
from sentinel_rag.api import create_app
from sentinel_rag.config import Settings


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        index_path=tmp_path / "test_index.json",
        docs_dir=Path("sample_data"),
        max_upload_bytes=2048,
    )
    return TestClient(create_app(settings))


def test_health_and_security_headers(tmp_path: Path):
    client = _make_client(tmp_path)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
    body = res.json()
    assert body["documents"] == 3
    assert body["chunks"] > 0


def test_ingest_query_delete_lifecycle(tmp_path: Path):
    client = _make_client(tmp_path)
    ing = client.post(
        "/api/ingest",
        json={
            "source": "canary.md",
            "text": "Canary deployments shift five percent of production traffic to a new revision before full rollout.",
        },
    )
    assert ing.status_code == 200
    doc_id = ing.json()["doc_id"]

    q = client.post("/api/query", json={"query": "How do canary deployments shift traffic?", "mode": "hybrid", "top_k": 3})
    assert q.status_code == 200
    data = q.json()
    assert data["results"][0]["source"] == "canary.md"
    assert data["answer"]["faithfulness_score"] > 0.5

    d = client.delete(f"/api/documents/{doc_id}")
    assert d.status_code == 200
    assert d.json()["removed_chunks"] >= 1


def test_upload_validation_and_size_limit(tmp_path: Path):
    client = _make_client(tmp_path)
    bad_ext = client.post("/api/upload", files={"file": ("script.sh", b"echo hi", "text/plain")})
    assert bad_ext.status_code == 400

    too_big = client.post("/api/upload", files={"file": ("big.txt", b"a" * 4096, "text/plain")})
    assert too_big.status_code == 413


def test_evaluate_endpoint(tmp_path: Path):
    client = _make_client(tmp_path)
    res = client.post("/api/evaluate", json={"k": 3})
    assert res.status_code == 200
    modes = res.json()["modes"]
    assert set(modes.keys()) == {"bm25", "vector", "hybrid"}
    assert modes["hybrid"]["hit_rate_at_k"] >= 0.8
