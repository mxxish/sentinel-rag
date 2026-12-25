"""Quantitative evaluation harness for comparing retrieval modes."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .retrieval import HybridRetriever
from .synthesizer import synthesize_extractive


@dataclass(frozen=True)
class EvalCase:
    query: str
    relevant_sources: list[str]
    expected_keywords: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.expected_keywords is None:
            object.__setattr__(self, "expected_keywords", [])


@dataclass(frozen=True)
class EvalReport:
    mode: str
    k: int
    total_cases: int
    hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    avg_faithfulness: float
    keyword_coverage: float
    per_case: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "k": self.k,
            "total_cases": self.total_cases,
            "hit_rate_at_k": round(self.hit_rate_at_k, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "avg_faithfulness": round(self.avg_faithfulness, 4),
            "keyword_coverage": round(self.keyword_coverage, 4),
            "per_case": self.per_case,
        }


def load_eval_cases(path: Path) -> list[EvalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must be a JSON array of cases.")
    cases: list[EvalCase] = []
    for entry in data:
        cases.append(
            EvalCase(
                query=str(entry["query"]),
                relevant_sources=[str(s) for s in entry["relevant_sources"]],
                expected_keywords=[str(kw) for kw in entry.get("expected_keywords", [])],
            )
        )
    return cases


def _compute_ndcg(rels: list[int], ideal_count: int) -> float:
    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1))
    ideal = [1] * min(len(rels), max(0, ideal_count))
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_retriever(
    retriever: HybridRetriever,
    cases: list[EvalCase],
    k: int = 5,
    mode: str = "hybrid",
) -> EvalReport:
    if not cases:
        raise ValueError("Evaluation requires at least one EvalCase.")

    hits = 0
    recalls: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    faithfulness_scores: list[float] = []
    kw_coverages: list[float] = []
    details: list[dict[str, Any]] = []

    for case in cases:
        results = retriever.search(case.query, top_k=k, mode=mode)
        relevant = set(case.relevant_sources)
        retrieved_sources = [r.chunk.source for r in results]
        seen_rel: set[str] = set()
        rels: list[int] = []
        first_rank = 0

        for idx, src in enumerate(retrieved_sources, start=1):
            is_new_rel = src in relevant and src not in seen_rel
            if is_new_rel:
                seen_rel.add(src)
                rels.append(1)
                if first_rank == 0:
                    first_rank = idx
            else:
                rels.append(0)

        hit = 1 if seen_rel else 0
        hits += hit
        recall = len(seen_rel) / max(1, len(relevant))
        rr = (1.0 / first_rank) if first_rank > 0 else 0.0
        ndcg = _compute_ndcg(rels, len(relevant))

        synth = synthesize_extractive(case.query, results)
        ans_lower = synth.answer.lower()
        if case.expected_keywords:
            kw_cov = sum(1 for kw in case.expected_keywords if kw.lower() in ans_lower) / len(case.expected_keywords)
        else:
            kw_cov = 1.0

        recalls.append(recall)
        rrs.append(rr)
        ndcgs.append(ndcg)
        faithfulness_scores.append(synth.faithfulness_score)
        kw_coverages.append(kw_cov)

        details.append(
            {
                "query": case.query,
                "relevant_sources": case.relevant_sources,
                "retrieved_sources": retrieved_sources,
                "hit": bool(hit),
                "recall": round(recall, 4),
                "rr": round(rr, 4),
                "ndcg": round(ndcg, 4),
                "faithfulness": round(synth.faithfulness_score, 4),
                "keyword_coverage": round(kw_cov, 4),
            }
        )

    total = len(cases)
    return EvalReport(
        mode=mode,
        k=k,
        total_cases=total,
        hit_rate_at_k=hits / total,
        recall_at_k=sum(recalls) / total,
        mrr=sum(rrs) / total,
        ndcg_at_k=sum(ndcgs) / total,
        avg_faithfulness=sum(faithfulness_scores) / total,
        keyword_coverage=sum(kw_coverages) / total,
        per_case=details,
    )
