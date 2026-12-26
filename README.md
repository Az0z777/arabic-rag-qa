# Arabic Document Question Answering Assistant (RAG)

A retrieval-augmented generation system for Arabic documents: it finds the passages that answer a question, hands them to a language model, and returns an answer grounded in that evidence, with the sources it used.

Group project by **Abdelmenem · Ezzat · Abdelmasih**.

The full application also lives in the team repository [Men3mSabry07/Arabic-RAG](https://github.com/Men3mSabry07/Arabic-RAG); this repository holds the code, the deck and the generation notebook.

## Contents

| Path | What it is |
| --- | --- |
| `backend/` | FastAPI app: `main.py` exposes `POST /search` and `POST /chat`, with the Arabic system prompt; `llm_client.py` calls the generation server |
| `frontend/` | Static chat UI (`index.html`, `script.js`, `style.css`) and `serve.py`, a small server that serves the UI on port 8080 and proxies `POST /chat` to the backend |
| `rag/retrieval.py` | Dense retrieval: E5 query embedding against the chunk matrix, best chunk per passage, top-k passages |
| `src/` | Data pipeline: `prepare_knowledge_base.py`, `chunking.py`, `embeddings.py`, and `evaluation.py` (Recall@1/3/5 and MRR) |
| `run.bat` | Windows launcher: starts the backend, waits for it, then starts the frontend |
| `gemma4_12b_api_server.ipynb` | Notebook that serves Gemma 4 12B behind a FastAPI `/generate` endpoint and opens a cloudflared tunnel |
| `Arabic_RAG_Project_Presentation.pptx` / `.pdf` | Project deck (13 slides), in PowerPoint and PDF |

## Dataset

[ArabicRAGB](https://huggingface.co/datasets/HeshamHaroon/ArabicRAGB): 13,163 raw question–passage records, 3,517 unique passage IDs, 2,585 passages after cleaning. The passages cover MSA, Egyptian, Gulf, Levantine and Maghrebi Arabic.

What made it hard:

- Wikipedia markup and citation residue (`[\[409\]]`, reference artifacts, broken links, URL syntax)
- Wiki tables, infoboxes and navigation templates mixed into the text
- Very long passages (one of 61,532 characters)
- Repeated or overlapping text and non-Arabic fragments

Cleaning was agent-assisted: regex for the predictable noise, plus rewriting tables into readable text where regex was not enough.

## Pipeline

1. **Normalize** (`src/prepare_knowledge_base.py`): remove diacritics and tatweel, unify alef forms (أ إ آ → ا), normalize whitespace.
2. **Chunk** (`src/chunking.py`): adaptive balanced token-based chunking with the E5 tokenizer, no special tokens. A passage up to 500 tokens stays one chunk; longer passages are split into balanced, overlapping chunks with a fixed 50-token overlap, and every chunk keeps its passage ID.
3. **Embed** (`src/embeddings.py`): `intfloat/multilingual-e5-base` with the `passage: ` prefix, 768-dimensional L2-normalized vectors, saved as `Data/embeddings.npy` next to `Data/embedded_chunks.jsonl`.
4. **Retrieve** (`rag/retrieval.py`): the question is embedded with the `query: ` prefix and compared by cosine similarity against every chunk; a passage scores as its best chunk, and the top-5 passages are returned.
5. **Generate**: the retrieved passages are joined into a context block and sent with the question and the Arabic system prompt to Gemma 4 12B, which answers from that context. The API returns the answer plus the source passages.

Two indexes were built from the same pipeline:

| Use | Limit / overlap | Chunks |
| --- | --- | --- |
| Application | 500 / 50 | 4,861 |
| Retrieval experiments | 600 / 50 | 4,336 |

### Retrieval experiments

Beyond the dense pipeline the app uses, two stronger retrieval setups were evaluated offline (deck slides 7–10): a hybrid of dense top-50 and BM25 top-50 fused with Reciprocal Rank Fusion, and the same hybrid followed by reranking with `BAAI/bge-reranker-v2-m3`.

## Results

Retrieval metrics on the experiment index (4,336 chunks, 9,711 queries). These are retrieval metrics, not answer accuracy.

| Approach | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | --- | --- | --- | --- |
| Dense | 56.86% | 80.41% | 86.16% | 0.7000 |
| Hybrid | 61.78% | 83.93% | 88.26% | 0.7397 |
| Hybrid + Reranking | **84.10%** | **95.55%** | **97.13%** | **0.8982** |

- Reranking gives the largest gain: **+22.3 points of Recall@1**, after +4.9 from the hybrid stage.
- Candidate Recall@50 before reranking: 99.16%, so the right passage was almost always among the candidates.
- Hybrid and reranked MRR count a miss outside the top-50 as 0.
- Separate application baseline (4,861 chunks): Recall@1 57.34%, @3 81.70%, @5 87.79%, MRR 0.7080.
- Answer quality was not formally evaluated.

## Models

| Role | Model |
| --- | --- |
| Embedding | `intfloat/multilingual-e5-base` |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| Language model | `google/gemma-4-12B-it` |

All pretrained, no fine-tuning.

## Running it

### 1. Data files (not in the repo)

The raw and generated data is too large to commit: `Data/raw.jsonl` (~63 MB), `Data/embeddings.npy` (~15 MB), and the intermediate `chunks.jsonl`, `embedded_chunks.jsonl`, `preprocessed_knowledge_base.jsonl`, `final_cleaned_passages.jsonl` (~10 MB each). They are ignored by `.gitignore`. To rebuild them, put the cleaned passages in `Data/final_cleaned_passages.jsonl` (columns `passage_id`, `passage_text`), then from the project root:

```bash
python src/prepare_knowledge_base.py   # -> Data/preprocessed_knowledge_base.jsonl
python src/chunking.py                 # -> Data/chunks.jsonl
python src/embeddings.py               # -> Data/embeddings.npy + Data/embedded_chunks.jsonl
```

`src/evaluation.py` reads `Data/raw.jsonl` (columns `query`, `passage_id`) and prints Recall@1/3/5 and MRR.

### 2. Generation server

Run `gemma4_12b_api_server.ipynb` on a GPU machine (it was built on Kaggle with a T4). It loads `google/gemma-4-12B-it` in 4-bit, serves `POST /generate` on port 8000, and opens a `cloudflared` tunnel. Copy the tunnel URL it prints into `API_URL` in `backend/llm_client.py`: the URL there is a temporary tunnel and expires, so it has to be replaced each run.

### 3. Backend and frontend

```bash
pip install fastapi uvicorn requests pandas numpy sentence-transformers transformers
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
python frontend/serve.py
```

Then open http://127.0.0.1:8080. On Windows, `run.bat` starts both.

`POST /search` returns the retrieved passages for a question without generating an answer; `POST /chat` takes `{question, history}` and returns `{question, answer, sources}`.

## Team

Course group project, three authors: **Abdelmenem**, **Ezzat**, **Abdelmasih**.
