# RAG over PDFs

A readable, from-scratch RAG pipeline for PDFs. Ingests text, tables and figures, strips running headers, chunks by token, embeds into ChromaDB, and answers questions with cited sources via OpenRouter. Refuses when the answer isn't in the document.

No framework hides the retrieval logic — every stage is a separate, inspectable cell.

---

## How it works

```
PDF ──► page extraction ──► header stripping ──► token chunking ──► embeddings
         (text/tables/figures)                                        │
                                                                      ▼
question ──► embed ──► ChromaDB similarity search ──► score filter ──► LLM ──► cited answer
```

| Stage | What happens |
|---|---|
| **Ingestion** | `pymupdf` walks each page and pulls three kinds of content: body text, tables (converted to Markdown), and figures (rasterized and described by a vision model). |
| **Header stripping** | Running headers are detected by counting lines that repeat at page edges across the document, then removed before chunking. No hardcoded header text, so it generalizes to any PDF. |
| **Chunking** | `tiktoken` splits on token boundaries with configurable size and overlap, so chunks respect the embedding model's context limit. |
| **Embedding** | `sentence-transformers` encodes each chunk with normalized embeddings. |
| **Storage** | Vectors persist to a local ChromaDB collection with cosine distance, alongside source file, page number, and content type as metadata. |
| **Retrieval** | Queries are embedded and matched against the collection, with a minimum-score cutoff to drop irrelevant chunks. |
| **Generation** | An LLM (via OpenRouter) answers using only the retrieved context, with a system prompt that requires source-and-page citations and mandates refusal when the context is empty. |

---

## Why header stripping

A concrete example from the bundled report. The question:

> *"What's the name of the Sustainability Leader in LM Wind Power?"*

The answer is on page 8, in a contact block:

```
Katelyn Huber
Sustainability Leader
Katelyn.Huber@lmwindpower.com
```

But 15 of the document's 37 pages begin with the identical boilerplate block:

```
Introduction
People and society
Carbon neutrality
Circularity
LM Wind Power Sustainability Performance 2022
```

That block contains *both* query terms — "Sustainability" and "LM Wind Power" — so it drags every chunk's embedding toward the same "sustainability report" centroid. Page 8 is the one relevant page *without* that header, which is exactly why it can lose.

The detection is statistical, not hardcoded: lines appearing at page edges on ≥30% of pages are treated as boilerplate. On this document it finds exactly the 5 real header lines, is threshold-insensitive (identical result from 15% to 50%), and loses no real content.

### It is a trade-off, not a free win

Measured rank of the answer chunk, raw text vs. stripped:

| Embedder | Chunk | Raw | Stripped |
|---|---|---|---|
| all-MiniLM-L6-v2 | 200/40 | 44 | **11** |
| all-MiniLM-L6-v2 | 100/20 | 53 | **24** |
| bge-base-en-v1.5 | 100/20 | **5** | 11 |
| bge-base-en-v1.5 | 200/40 | **27** | 43 |

Stripping helps a lot with a weaker embedder and larger chunks, and hurts with `bge-base` at 100/20 — where the raw text already ranked the answer 5th. Across a 20-question set the aggregate MRR moves slightly negative for both models.

What stripping reliably does is remove noise: **29 chunks** carried the header text before, **0** after. Treat it as corpus cleanup that helps some configurations, not a universal retrieval improvement. If you change embedder or chunk size, re-measure.

---

## Layout

```
RAG_pipeline.ipynb        # minimal walkthrough: chunk → embed → search → answer
RAG_with_vectorDB.ipynb   # full pipeline: PDF ingestion → ChromaDB → cited answers
pdf/                      # source documents
chromadb/                 # persisted vector store (gitignored)
image/                    # scratch space for rendered page images (gitignored)
```

`RAG_pipeline.ipynb` is the teaching version — a single hardcoded document, in-memory vectors, no persistence. Read it first to see the shape of the problem.

`RAG_with_vectorDB.ipynb` is the real pipeline, with PDF parsing, a persistent store, and metadata-aware retrieval.

---

## Setup

Requires Python 3.12+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install pymupdf tiktoken sentence-transformers chromadb openai python-dotenv scikit-learn
```

Create a `.env` in the project root:

```env
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
HF_TOKEN=hf_...
```

`HF_TOKEN` is optional but avoids Hugging Face rate limits when downloading embedding models.

---

## Usage

1. Drop one or more PDFs into `pdf/`.
2. Open `RAG_with_vectorDB.ipynb` and run the cells in order.
3. Ask a question:

```python
ask_llm("What's the name of the Sustainability Leader in LM Wind Power?", 5)
```

Output:

```
Question: What's the name of the Sustainability Leader in LM Wind Power?

Response: The Sustainability Leader at LM Wind Power is Katelyn Huber
(Katelyn.Huber@lmwindpower.com, +45 79 84 09 70) (D4G_22.pdf p.8).
```

Ingestion is a one-time cost — the collection persists to `chromadb/`, and re-running skips files already indexed.

To force a full re-index (required after changing chunk size or embedding model):

```python
chroma_client.delete_collection("pdf_chunks")
```

---

## Configuration

All knobs live in one cell:

| Variable | Default | Purpose |
|---|---|---|
| `PDF_FOLDER` | `./pdf` | Directory scanned for source documents |
| `DB_PATH` | `chromadb` | On-disk location of the vector store |
| `LLM_TEXT_MODEL` | `z-ai/glm-5.3-flash` | Model used for answer generation |
| `VISION_MODEL` | `qwen/qwen4-35b-a3b` | Model used to describe figures — **currently commented out, see Known issues** |
| `EMBED_MODEL` | `baai/bge-base-en-v1.5` | Sentence-transformers embedding model |
| `TIKTOKEN_MODEL` | `cl100k_base` | Tokenizer used for chunk boundaries |
| `_chunk_size` | `100` | Chunk size in tokens |
| `_overlap` | `20` | Token overlap between adjacent chunks |
| `MIN_SCORE` | `0.2` | Minimum cosine similarity to keep a chunk |

Changing `_chunk_size`, `_overlap`, or `EMBED_MODEL` invalidates the existing collection — delete it and re-ingest.

### On `QUERY_PREFIX`

The config has a commented-out `QUERY_PREFIX`:

```python
# QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
```

It is **deliberately disabled**. `bge-*-v1.5` was trained to work without an instruction prefix, and the prefix is only meant for short-query-to-long-passage retrieval. With ~100-token chunks the query and passage are comparable in size, so the instruction adds noise.

Measured over 50 questions with `bge-base-en-v1.5`:

| Variant | top-5 | top-10 | MRR |
|---|---|---|---|
| no prefix | **36/50** | **42/50** | **0.620** |
| with prefix | 34/50 | 39/50 | 0.561 |

Per-question it was better on 8, worse on 17, tied on 25. It also compresses the similarity distribution (mean 0.525 → 0.446), which breaks `MIN_SCORE` calibration. Leave it off unless you switch to a model that requires one (E5 and Instructor models do, and they need asymmetric `query:` / `passage:` prefixes).

---

## Design notes

- **Everything runs locally** except the LLM and vision calls, which go through OpenRouter.
- **Metadata travels with every chunk**, so answers can cite `file.pdf p.8` rather than asserting facts from nowhere.
- **Refusal is a feature.** The system prompt forbids answering outside the retrieved context, so an empty or irrelevant retrieval produces an honest "I don't have that information" instead of a hallucination.
- **Tables are converted to Markdown** before embedding, which preserves row/column structure that plain text extraction destroys.
- **Figures are described by a vision model** and stored as text chunks, so charts become searchable.

---

## Known issues

- **`VISION_MODEL` is commented out but still referenced.** `describe_image()` uses it, so any page that triggers the figure path raises `NameError`. Uncomment the variable or guard the call before relying on figure extraction.
- **`MIN_SCORE` is inert at its current value.** With `bge-base` and 100-token chunks, every chunk scores above 0.2 (observed range 0.307–0.764), so the filter never rejects anything. Raise it to ~0.45 if you want it to do work.
- **`MIN_SCORE` is applied after `n_results=top_k`**, so it can only shrink the result set, never widen it.
- **`chunking()` prints every chunk** on every call, which floods the notebook output on a large PDF.
- **Retrieval is dense-only.** Rare proper nouns in short passages can rank poorly against long prose chunks. Hybrid dense + lexical retrieval (TF-IDF or BM25, fused by normalized score) measurably improves this — on the example above it moves the answer chunk from rank 25 to rank 3.
- **Re-ingestion is all-or-nothing.** There is no incremental update when a PDF changes.

---

## Stack

`pymupdf` · `tiktoken` · `sentence-transformers` · `chromadb` · `openai` (OpenRouter-compatible) · `scikit-learn`
