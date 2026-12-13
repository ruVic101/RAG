# Hybrid RAG over PDFs

Dense + lexical retrieval over PDFs, fused by a cross-encoder reranker. Ingests text, tables and figures, embeds them into ChromaDB, retrieves with **both** vector similarity and **BM25** keyword search, reranks the union, and answers with cited sources.

The dense-only pipeline lives in [`README.md`](./README.md) and [`RAG_with_vectorDB.ipynb`](./RAG_with_vectorDB.ipynb). This document covers the hybrid variant in [`Hybrid_RAG_with_langchain_bm25_openai.ipynb`](./Hybrid_RAG_with_langchain_bm25_openai.ipynb).

---

## Why hybrid

Dense retrieval alone is weak on **rare proper nouns in short passages** — an exact token like `Katelyn Huber` or `1,238,196` gets averaged into a "sustainability report" centroid and loses to long generic prose. BM25 nails those exact matches but misses paraphrase.

Running both and reranking the union covers each other's blind spot. In the bundled report, the answer for *"What was the Total carbon footprint values in the image?"* lives in the carbon table on page 10. The hybrid path puts the raw-text extraction of that page first at rerank score `0.537`, with the Markdown table version of the same page right behind at `0.402` — both retrievers contributed, and the reranker kept both.

---

## Pipeline

```mermaid
flowchart TD
    A[PDF] --> B[strip_header_and_footer<br/>40pt top/bottom clip]
    B --> C[per page: text / tables / figures]
    C --> D[tiktoken chunking<br/>100 tokens, 20 overlap]
    D --> E[OpenAI text-embedding-3-small<br/>via OpenRouter]
    E --> F[(ChromaDB<br/>pdf_chunks_new, cosine)]

    Q[question] --> G[dense: similarity_search<br/>k = CANDIDATE_K]
    Q --> H[lexical: BM25Retriever<br/>k = CANDIDATE_K]
    F --> G
    F --> H
    G --> I[dedup on<br/>source + page + type + text]
    H --> I
    I --> J[CrossEncoder rerank<br/>baai/bge-reranker-base]
    J --> K[top_k chunks]
    K --> L[LLM via OpenRouter]
    L --> M[cited answer]
```

| Stage | Implementation |
|---|---|
| **Extraction** | `pymupdf` walks each page and pulls three content kinds: body text, tables (via `page.find_tables()` → Markdown), and figures (rasterized at 120 dpi and described by a vision model). |
| **Header/footer stripping** | A fixed clip rectangle removes the top and bottom 40 points of every page before text extraction. Cheap and predictable, but it is a **geometric crop, not boilerplate detection** — see [Known issues](#known-issues). |
| **Chunking** | `tiktoken` (`cl100k_base`) splits on token boundaries at 100 tokens with 20 tokens of overlap. |
| **Embedding** | `OpenAIEmbeddings` pointed at OpenRouter, model `openai/text-embedding-3-small`. |
| **Storage** | Local ChromaDB at `chromadb1/`, collection `pdf_chunks_new`, cosine space. Each chunk carries `source`, `page_no`, `type` (`text` / `table` / `figure`). |
| **Dense retrieval** | `langchain_chroma` `similarity_search` over the same collection. |
| **Lexical retrieval** | `BM25Retriever` built once from every stored document, cached in the module-level `bm25_retriever`. |
| **Fusion** | Union of both result sets, deduplicated on `(source, page_no, type, page_content)`. No score normalization — the reranker does the arbitration. |
| **Reranking** | `CrossEncoder("baai/bge-reranker-base")` scores each `(question, chunk)` pair; the top `top_k` survive. |
| **Generation** | LLM via OpenRouter, system prompt restricted to the retrieved context, citation format `(file.pdf p.N)`, explicit refusal when context is empty. |

---

## Layout

```
Hybrid_RAG_with_langchain_bm25_openai.ipynb   # hybrid pipeline (this README)
RAG_with_vectorDB.ipynb                       # dense-only pipeline
RAG_pipeline.ipynb                            # minimal teaching version
pdf/                                          # source documents
chromadb1/                                    # persisted vector store (gitignored)
image/                                        # scratch space for rendered pages (gitignored)
pyproject.toml                                # declared dependencies
uv.lock                                       # pinned resolution
requirements.txt                              # direct dependencies, pinned
```

---

## Setup

Requires Python 3.12+.

Dependencies are declared in `pyproject.toml` and fully pinned in `uv.lock`. Two ways to install:

```bash
uv sync                              # creates/updates .venv from the lockfile (reproducible)
```

```bash
uv pip install -r requirements.txt   # into an existing environment
```

`requirements.txt` lists only the **direct** dependencies, pinned to the versions in `uv.lock`; transitive packages are resolved by pip. Use `uv sync` when you need an exact reproduction of the locked environment.

Create a `.env` in the project root:

```env
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
HF_TOKEN=hf_...
```

The notebooks read `os.environ` directly and never call `load_dotenv()`, so the variables must actually be exported into the kernel's environment — either by launching Jupyter from a shell that sourced `.env`, or by pointing VS Code's `python.envFile` at it.

`HF_TOKEN` is optional but avoids Hugging Face rate limits when `CrossEncoder` downloads `bge-reranker-base` on first run.

---

## Usage

1. Drop one or more PDFs into `pdf/`.
2. Open `Hybrid_RAG_with_langchain_bm25_openai.ipynb` and run the cells in order.
3. Ask a question:

```python
ask_llm("What was the Total carbon footprint values in the image?", 5)
```

Output:

```
Question: What was the Total carbon footprint values in the image?

Response: Based on the context, the Total carbon footprint values (in tons CO2e) were:

| Year | Total carbon footprint (tons CO2e) | Change |
|------|-----------------------------------|--------|
| 2022 | 1,238,196 | (-9%) |
| 2021 | 1,361,732 | (10%) |
| 2020 | 1,235,114 | (6%) |
| 2019 | 1,168,652 | — |

(D4G_22.pdf p.10)
```

`ask_llm` calls `parse_pdf()` first, so ingestion is idempotent — files already present in the collection are skipped by name.

To force a full re-index (required after changing chunk size or embedding model):

```python
chroma_client.delete_collection("pdf_chunks_new")
```

Or set `FRESH_START = 1` in the config cell.

To inspect what the vision model extracted:

```python
figure_data = chroma_collection.get(where={"type": "figure"}, include=["documents", "metadatas"])
```

---

## Configuration

All knobs live in one cell:

| Variable | Default | Purpose |
|---|---|---|
| `PDF_FOLDER` | `./pdf` | Directory scanned for source documents |
| `DB_PATH` | `chromadb1` | On-disk location of the vector store |
| `LLM_TEXT_MODEL` | `z-ai/glm-5.3-flash` | Model used for answer generation |
| `VISION_MODEL` | `qwen/qwen4-35b-a3b` | Model used to describe figures |
| `EMBEDDING_MODEL` | `openai/text-embedding-3-small` | Embedding model, served through OpenRouter |
| `RERANK_MODEL` | `baai/bge-reranker-base` | Cross-encoder used to fuse dense + lexical results |
| `TIKTOKEN_MODEL` | `cl100k_base` | Tokenizer used for chunk boundaries |
| `_chunk_size` | `100` | Chunk size in tokens |
| `_overlap` | `20` | Token overlap between adjacent chunks |
| `CANDIDATE_K` | `20` | Candidates pulled from **each** retriever before fusion |
| `FINAL_TOP_K` | `5` | Intended default for the reranked output — **currently unused, see Known issues** |
| `MIN_SCORE` | `0.2` | Intended similarity cutoff — **currently unused, see Known issues** |
| `FRESH_START` | `0` | Set to `1` to drop the collection on startup |

Changing `_chunk_size`, `_overlap`, or `EMBEDDING_MODEL` invalidates the existing collection — delete it and re-ingest.

---

## Design notes

- **Two retrievers, one reranker.** Dense and BM25 each contribute `CANDIDATE_K` candidates; the cross-encoder is the only thing that decides the final order. This avoids having to calibrate cosine scores against BM25 scores, which live on incomparable scales.
- **Deduplication happens before reranking**, so a chunk found by both retrievers is scored once, not twice.
- **Metadata travels with every chunk**, so answers cite `file.pdf p.10` instead of asserting facts from nowhere.
- **Tables are converted to Markdown** before embedding, preserving row/column structure that plain text extraction destroys. The page-10 carbon table is retrievable both as raw text and as a Markdown table — the reranker picks whichever matches the question better.
- **Figures are described by a vision model** and stored as text chunks, so charts become searchable.
- **Refusal is a feature.** The system prompt forbids answering outside the retrieved context, so an empty or irrelevant retrieval produces an honest "I don't have that information" instead of a hallucination.
- **Everything runs locally** except the LLM, vision, and embedding calls, which go through OpenRouter.

---

## Known issues

**Retrieval**

- **`MIN_SCORE` is never applied.** It is defined in the config cell but `search()` does not reference it, so no chunk is ever filtered by similarity.
- **`FINAL_TOP_K` is never applied.** `ask_llm(question, top_k)` takes `top_k` as an argument, so the config value is dead weight.
- **`build_BM25Retreiver` ignores its `candidate_k` argument on the cached path.** It sets `bm25_retriever.k = CANDIDATE_K` instead of `candidate_k`.
- **The BM25 index is cached in a module-level global.** After ingesting a new PDF, the retriever still holds the old corpus until the kernel restarts.
- **`search()` prints every top candidate** with its full text, which floods the notebook output.

**Ingestion**

- **Header stripping is a fixed 40-point crop**, not statistical boilerplate detection. It removes real content if a page has meaningful text in the top or bottom 40 points, and it does nothing about a header that sits lower on the page.
- **`chunking()` prints every chunk** on every call.
- **Figure chunks can be the literal string `NONE`.** When the vision model finds no meaningful visuals it replies `NONE`, and that string is embedded and stored as a `figure` chunk — three pages of the bundled report are indexed this way. Filter these out before embedding.
- **Re-ingestion is all-or-nothing per file.** The skip check is `where={"source": filename}`, so a changed PDF is skipped entirely rather than re-indexed.
- **`parse_pdf()` runs on every `ask_llm()` call.** Cheap when everything is already indexed, but it re-walks the folder each time.

**Code hygiene**

- `from re import M` and `from importlib import metadata` are unused imports.
- `build_BM25Retreiver` is misspelled (`Retreiver`).
- `embedder.embed_documents(texts)` is called without `normalize_embeddings`; harmless for OpenAI embeddings (already unit-length) but inconsistent with the dense-only notebook.

---

## Stack

`pymupdf` · `tiktoken` · `sentence-transformers` · `chromadb` · `openai` (OpenRouter-compatible) · `langchain` · `langchain-chroma` · `langchain-community` · `langchain-openai` · `rank-bm25`
