"""FastAPI server for Sentinel RAG with security headers and web playground."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .chunker import Document, load_directory, make_doc_id, parse_document_bytes
from .config import Settings
from .evaluator import evaluate_retriever, load_eval_cases
from .retrieval import HybridRetriever
from .synthesizer import generate_answer

STATIC_DIR = Path(__file__).parent / "static"


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid"


class TextIngestRequest(BaseModel):
    source: str = Field(..., min_length=1, max_length=160)
    text: str = Field(..., min_length=10, max_length=200_000)


class EvalRequest(BaseModel):
    k: int = Field(default=3, ge=1, le=20)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    app = FastAPI(
        title="Sentinel RAG",
        version="1.0.0",
        description="Local Hybrid Retrieval-Augmented Generation engine & evaluation bench.",
    )

    retriever = HybridRetriever.load(cfg.index_path)
    if not retriever.chunks and cfg.docs_dir.is_dir():
        docs = load_directory(cfg.docs_dir)
        if docs:
            retriever.add_documents(docs, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
            retriever.save(cfg.index_path)

    app.state.settings = cfg
    app.state.retriever = retriever

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'"
        )
        return response

    @app.get("/")
    def index():
        page = STATIC_DIR / "index.html"
        if page.is_file():
            return FileResponse(page)
        return JSONResponse({"status": "ok", "service": "sentinel-rag"})

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "version": "1.0.0",
            "chunks": len(app.state.retriever.chunks),
            "documents": len(app.state.retriever.list_documents()),
            "llm_configured": bool(cfg.llm_api_base and cfg.llm_api_key),
        }

    @app.get("/api/documents")
    def list_documents():
        return {
            "documents": app.state.retriever.list_documents(),
            "total_chunks": len(app.state.retriever.chunks),
        }

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str):
        if not doc_id.isalnum() or len(doc_id) > 64:
            raise HTTPException(status_code=400, detail="Invalid document ID format.")
        removed = app.state.retriever.remove_document(doc_id)
        if removed == 0:
            raise HTTPException(status_code=404, detail="Document not found.")
        app.state.retriever.save(cfg.index_path)
        return {"doc_id": doc_id, "removed_chunks": removed}

    @app.post("/api/ingest")
    def ingest_text(payload: TextIngestRequest):
        safe_source = Path(payload.source).name.strip()
        if not safe_source:
            raise HTTPException(status_code=400, detail="Invalid source name.")
        doc = Document(
            doc_id=make_doc_id(safe_source, payload.text),
            source=safe_source,
            text=payload.text.strip(),
            metadata={"extension": "inline", "char_count": len(payload.text.strip())},
        )
        added = app.state.retriever.add_documents(
            [doc], chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
        )
        app.state.retriever.save(cfg.index_path)
        return {
            "doc_id": doc.doc_id,
            "source": doc.source,
            "added_chunks": added,
            "total_chunks": len(app.state.retriever.chunks),
        }

    @app.post("/api/upload")
    async def upload_document(file: UploadFile = File(...)):
        if not file.filename:
            raise HTTPException(status_code=400, detail="Filename is required.")
        raw = await file.read(cfg.max_upload_bytes + 1)
        if len(raw) > cfg.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds max allowed size.")
        try:
            doc = parse_document_bytes(file.filename, raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        added = app.state.retriever.add_documents(
            [doc], chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
        )
        app.state.retriever.save(cfg.index_path)
        return {
            "doc_id": doc.doc_id,
            "source": doc.source,
            "added_chunks": added,
            "total_chunks": len(app.state.retriever.chunks),
        }

    @app.post("/api/query")
    def query_index(payload: QueryRequest):
        results = app.state.retriever.search(payload.query, top_k=payload.top_k, mode=payload.mode)
        synthesis = generate_answer(
            query=payload.query,
            results=results,
            llm_api_base=cfg.llm_api_base,
            llm_api_key=cfg.llm_api_key,
            llm_model=cfg.llm_model,
        )
        return {
            "query": payload.query,
            "mode": payload.mode,
            "answer": synthesis.to_dict(),
            "results": [r.to_dict() for r in results],
        }

    @app.post("/api/evaluate")
    def run_eval(payload: EvalRequest):
        eval_file = cfg.docs_dir.parent / "benchmarks" / "eval_set.json"
        if not eval_file.is_file():
            eval_file = Path("benchmarks/eval_set.json")
        if not eval_file.is_file():
            raise HTTPException(status_code=404, detail="benchmarks/eval_set.json not found.")
        cases = load_eval_cases(eval_file)
        comparison = {}
        for mode in ("bm25", "vector", "hybrid"):
            comparison[mode] = evaluate_retriever(app.state.retriever, cases, k=payload.k, mode=mode).to_dict()
        return {"k": payload.k, "total_cases": len(cases), "modes": comparison}

    return app


app = create_app()
