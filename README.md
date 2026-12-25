# Sentinel RAG

Production-ready, local-first **Hybrid Retrieval-Augmented Generation (RAG)** engine, quantitative evaluation harness, REST API, CLI, and interactive web playground. Runs completely offline with zero API keys required, and optionally connects to any OpenAI-compatible LLM endpoint.

## Features

- **Multi-format ingestion:** `.md`, `.txt`, `.json`, `.html` with HTML sanitization and path-traversal protection.
- **Semantic-aware recursive chunking:** Splits cleanly along headings, paragraphs, sentences, and words with configurable overlap.
- **Hybrid Retrieval (RRF):** Combines pure-Python `BM25Okapi` lexical scoring and L2-normalized `TF-IDF` cosine vector similarity via Reciprocal Rank Fusion (`k=60`).
- **Grounded citation synthesis:** Deterministic extractive answer builder with inline `[1]`/`[2]` citations and lexical faithfulness score, plus an optional OpenAI-compatible LLM adapter.
- **Quantitative eval harness:** Computes `Hit@K`, `Recall@K`, `MRR`, `NDCG@K`, `Faithfulness`, and `Keyword Coverage` across `bm25`, `vector`, and `hybrid` modes.
- **Hardened FastAPI server + Web UI:** Security headers (`CSP`, `X-Frame-Options`, `X-Content-Type-Options`), upload allowlist, size limits, and interactive playground.

## Architecture

```mermaid
flowchart LR
    Docs["Docs (.md/.txt/.json/.html)"] --> Loader["Safe Loader & Chunker"]
    Loader --> Store["JSON Index Store"]
    Store --> BM25["BM25Okapi Index"]
    Store --> Vec["TF-IDF Cosine Index"]
    Query["User Query"] --> BM25
    Query --> Vec
    BM25 --> RRF["Reciprocal Rank Fusion"]
    Vec --> RRF
    RRF --> Synth["Extractive / Optional LLM Synthesizer"]
    Synth --> Out["Grounded Answer + Citations + Faithfulness"]
```

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` if you want to customize chunking or attach an optional OpenAI-compatible LLM endpoint.

## Usage

### Run the Web Playground & API
```bash
sentinel-rag serve --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### CLI Commands
```bash
sentinel-rag ingest sample_data --index data/sentinel_index.json
sentinel-rag query "How does Reciprocal Rank Fusion work?" --mode hybrid --top-k 3
sentinel-rag eval --docs sample_data --eval-set benchmarks/eval_set.json --k 3
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Index stats & LLM configuration status |
| `GET` | `/api/documents` | List indexed documents and chunk counts |
| `POST` | `/api/ingest` | Index inline text/markdown |
| `POST` | `/api/upload` | Upload validated document (`.md/.txt/.json/.html`) |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document from the index |
| `POST` | `/api/query` | Hybrid/BM25/vector search + grounded answer |
| `POST` | `/api/evaluate` | Benchmark all 3 retrieval modes |

## Testing

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
