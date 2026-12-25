"""Citation-backed answer synthesis with optional OpenAI-compatible LLM hook."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx

from .retrieval import SearchResult, tokenize

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class SynthesizedAnswer:
    query: str
    answer: str
    citations: list[dict[str, Any]]
    generator: str
    faithfulness_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": self.citations,
            "generator": self.generator,
            "faithfulness_score": round(self.faithfulness_score, 4),
        }


def compute_faithfulness(answer: str, results: list[SearchResult]) -> float:
    """Measure lexical grounding ratio of answer content tokens present in context."""
    ans_tokens = tokenize(answer)
    if not ans_tokens:
        return 0.0
    context_tokens: set[str] = set()
    for res in results:
        context_tokens.update(tokenize(res.chunk.text))
    if not context_tokens:
        return 0.0
    grounded = sum(1 for tok in ans_tokens if tok in context_tokens)
    return grounded / len(ans_tokens)


def synthesize_extractive(query: str, results: list[SearchResult], max_sentences: int = 4) -> SynthesizedAnswer:
    """Build a concise, strictly grounded answer directly from top retrieved chunks."""
    if not results:
        return SynthesizedAnswer(
            query=query,
            answer="No relevant passages were found in the indexed documents for this query.",
            citations=[],
            generator="extractive-local",
            faithfulness_score=0.0,
        )

    q_terms = set(tokenize(query))
    candidates: list[tuple[float, str, int, SearchResult]] = []
    seen: set[str] = set()

    for res_idx, res in enumerate(results, start=1):
        for raw_sentence in _SENTENCE_SPLIT_RE.split(res.chunk.text):
            sentence = raw_sentence.strip().lstrip("#-* ").strip()
            if len(sentence) < 25:
                continue
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            s_terms = set(tokenize(sentence))
            overlap = len(q_terms & s_terms) / max(1, len(q_terms))
            density = len(q_terms & s_terms) / max(1, math_sqrt(len(s_terms)))
            rank_bonus = 1.0 / (res_idx + 0.5)
            score = overlap * 2.0 + density * 0.6 + rank_bonus * 0.35
            if overlap > 0 or res_idx == 1:
                candidates.append((score, sentence, res_idx, res))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:max(1, max_sentences)]

    if not selected:
        fallback = results[0].chunk.text[:320].strip()
        answer = f"{fallback} [1]"
        citations = [
            {"id": 1, "source": results[0].chunk.source, "chunk_id": results[0].chunk.chunk_id, "score": round(results[0].score, 4)}
        ]
    else:
        lines: list[str] = []
        used_refs: dict[int, dict[str, Any]] = {}
        for _, sentence, ref_id, res in selected:
            lines.append(f"{sentence} [{ref_id}]")
            used_refs[ref_id] = {
                "id": ref_id,
                "source": res.chunk.source,
                "chunk_id": res.chunk.chunk_id,
                "score": round(res.score, 4),
                "excerpt": res.chunk.text[:220],
            }
        answer = " ".join(lines)
        citations = [used_refs[k] for k in sorted(used_refs)]

    faithfulness = compute_faithfulness(answer, results)
    return SynthesizedAnswer(
        query=query,
        answer=answer,
        citations=citations,
        generator="extractive-local",
        faithfulness_score=faithfulness,
    )


def math_sqrt(x: int) -> float:
    return x ** 0.5


def generate_answer(
    query: str,
    results: list[SearchResult],
    llm_api_base: str = "",
    llm_api_key: str = "",
    llm_model: str = "gpt-4o-mini",
    timeout_s: float = 20.0,
) -> SynthesizedAnswer:
    """Use configured OpenAI-compatible LLM when available; otherwise fall back locally."""
    if not (llm_api_base and llm_api_key) or not results:
        return synthesize_extractive(query, results)

    context_blocks = [
        f"[{i}] Source: {res.chunk.source}\n{res.chunk.text}"
        for i, res in enumerate(results, start=1)
    ]
    prompt = (
        "Answer the user question strictly using the numbered context passages below. "
        "Cite sources inline as [1], [2], etc. If the context does not contain the answer, say so.\n\n"
        f"Context:\n{chr(10).join(context_blocks)}\n\nQuestion: {query}"
    )

    endpoint = f"{llm_api_base.rstrip('/')}/chat/completions"
    payload = {
        "model": llm_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": "You are a precise, citation-grounded technical assistant."},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        with httpx.Client(timeout=timeout_s) as client:
            response = client.post(
                endpoint,
                headers={"Authorization": f"Bearer {llm_api_key}"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            text = data["choices"][0]["message"]["content"].strip()
    except Exception:
        return synthesize_extractive(query, results)

    citations = [
        {
            "id": i,
            "source": res.chunk.source,
            "chunk_id": res.chunk.chunk_id,
            "score": round(res.score, 4),
            "excerpt": res.chunk.text[:220],
        }
        for i, res in enumerate(results, start=1)
    ]
    return SynthesizedAnswer(
        query=query,
        answer=text,
        citations=citations,
        generator=f"llm:{llm_model}",
        faithfulness_score=compute_faithfulness(text, results),
    )
