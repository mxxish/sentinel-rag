# Hybrid Retrieval & Reciprocal Rank Fusion

Production search systems rarely rely on a single retrieval signal. Exact lexical methods like **BM25Okapi** excel at identifiers, error codes, and rare domain acronyms, while vector cosine similarity captures weighted term-distribution alignment across longer passages.

## Reciprocal Rank Fusion (RRF)

Sentinel RAG combines ranked lists from BM25 and L2-normalized TF-IDF cosine vectors using Reciprocal Rank Fusion:

`score(d) = w_bm25 / (k + rank_bm25(d)) + w_vec / (k + rank_vec(d))`

With a smoothing constant `k = 60`, RRF prevents outliers in raw score distributions from dominating the merged ranking and requires zero fragile score calibration.

## Chunking Strategy

Documents are split recursively along semantic boundaries (`##` headings, paragraphs, sentences, words) with configurable character overlap (`chunk_size=600`, `chunk_overlap=120`) so context straddling boundaries stays intact.
