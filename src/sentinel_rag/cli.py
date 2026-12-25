"""Command-line interface for Sentinel RAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chunker import load_directory
from .config import Settings
from .evaluator import evaluate_retriever, load_eval_cases
from .retrieval import HybridRetriever
from .synthesizer import generate_answer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sentinel-rag", description="Local Hybrid RAG engine & evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index all supported documents in a directory")
    p_ingest.add_argument("directory", type=Path, help="Folder containing .md/.txt/.json/.html files")
    p_ingest.add_argument("--index", type=Path, default=Path("data/sentinel_index.json"))
    p_ingest.add_argument("--chunk-size", type=int, default=600)
    p_ingest.add_argument("--overlap", type=int, default=120)

    p_query = sub.add_parser("query", help="Query the indexed corpus")
    p_query.add_argument("text", type=str, help="Question to answer")
    p_query.add_argument("--index", type=Path, default=Path("data/sentinel_index.json"))
    p_query.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    p_query.add_argument("--top-k", type=int, default=5)
    p_query.add_argument("--json", action="store_true", help="Emit JSON output")

    p_eval = sub.add_parser("eval", help="Benchmark BM25 vs Vector vs Hybrid retrieval")
    p_eval.add_argument("--eval-set", type=Path, default=Path("benchmarks/eval_set.json"))
    p_eval.add_argument("--docs", type=Path, default=Path("sample_data"))
    p_eval.add_argument("--k", type=int, default=3)

    p_serve = sub.add_parser("serve", help="Run the FastAPI server and web playground")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Settings.from_env()

    if args.command == "ingest":
        docs = load_directory(args.directory)
        retriever = HybridRetriever.load(args.index)
        added = retriever.add_documents(docs, chunk_size=args.chunk_size, chunk_overlap=args.overlap)
        retriever.save(args.index)
        print(f"Indexed {len(docs)} documents ({added} new chunks, {len(retriever.chunks)} total) -> {args.index}")
        return 0

    if args.command == "query":
        retriever = HybridRetriever.load(args.index)
        results = retriever.search(args.text, top_k=args.top_k, mode=args.mode)
        answer = generate_answer(
            query=args.text,
            results=results,
            llm_api_base=cfg.llm_api_base,
            llm_api_key=cfg.llm_api_key,
            llm_model=cfg.llm_model,
        )
        if args.json:
            print(json.dumps({"answer": answer.to_dict(), "results": [r.to_dict() for r in results]}, indent=2))
        else:
            print(f"\nAnswer ({answer.generator}, faithfulness={answer.faithfulness_score:.2f}):")
            print(answer.answer)
            print("\nCitations:")
            for c in answer.citations:
                print(f"  [{c['id']}] {c['source']} (score={c['score']})")
        return 0

    if args.command == "eval":
        docs = load_directory(args.docs)
        retriever = HybridRetriever()
        retriever.add_documents(docs, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
        cases = load_eval_cases(args.eval_set)
        summary = {}
        print(f"\nEvaluating {len(cases)} queries across {len(docs)} docs (K={args.k})")
        print(f"{'Mode':<10} {'Hit@K':<8} {'Recall@K':<10} {'MRR':<8} {'NDCG@K':<8} {'Faithful':<10} {'KW Cov'}")
        print("-" * 68)
        for mode in ("bm25", "vector", "hybrid"):
            rep = evaluate_retriever(retriever, cases, k=args.k, mode=mode)
            summary[mode] = rep.to_dict()
            print(
                f"{mode:<10} {rep.hit_rate_at_k:<8.3f} {rep.recall_at_k:<10.3f} "
                f"{rep.mrr:<8.3f} {rep.ndcg_at_k:<8.3f} {rep.avg_faithfulness:<10.3f} {rep.keyword_coverage:.3f}"
            )
        return 0

    if args.command == "serve":
        import uvicorn
        uvicorn.run("sentinel_rag.api:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
