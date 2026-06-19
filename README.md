# Production-Level RAG Demo — CloudFlow Documentation Assistant

 RAG system demonstrating production patterns: hybrid retrieval, reranking, citations, refusal gates, ACL filtering, offline evaluation, and structured observability.

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Ingestion]
    Docs[Markdown corpus] --> Parse[Parse and chunk]
    Parse --> Meta[Metadata and ACL]
    Meta --> Embed[Embed and index]
  end
  subgraph query [Query path]
    Q[User query] --> Rewrite[Query rewrite]
    Rewrite --> Retrieve[Hybrid BM25 + vector]
    Retrieve --> Rerank[Cross-encoder rerank]
    Rerank --> Gen[Grounded generation]
    Gen --> Cite[Citations and guardrails]
  end
  subgraph ops [Ops]
    Eval[Offline eval]
    Logs[JSONL request logs]
  end
  Embed --> Retrieve
  Eval --> Retrieve
  Logs --> query
```

## Features

| Feature | Implementation |
|---------|----------------|
| Structure-aware chunking | Parent (section) + child (512-token) chunks |
| Rich metadata | `doc_id`, `section`, `updated_at`, `acl_tags` |
| Hybrid retrieval | Dense embeddings (ChromaDB) + BM25 fused via RRF |
| Reranking | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) |
| Citations | Inline `[doc_id: section]` with scores in UI |
| Refusal gate | Low rerank confidence → graceful "I don't know" |
| Follow-up queries | Conversation memory + query rewriting |
| ACL filtering | Restrict docs by `engineering`, `hr`, `public` tags |
| Evaluation | 40-question golden set, before/after mode comparison |
| Vector DB | ChromaDB — persistent (`data/index/chroma`) or in-memory (`VECTOR_DB_EPHEMERAL=true`) |
| Observability | Per-request JSONL logs in `data/logs/` |

## Quick Start

```bash
cd rag-demo
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
copy .env.example .env          # optional: add OPENAI_API_KEY

# Build index
python scripts/ingest.py --force

# Run evaluation (vector_only vs hybrid vs hybrid_rerank)
python -m eval.run_eval

# Start API
python -m api.main

# Start UI (separate terminal)
streamlit run ui/app.py
```

API docs: http://localhost:8000/docs

## Example API Call

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is ERR-AUTH-401?\", \"retrieval_mode\": \"hybrid_rerank\"}"
```

ACL-restricted query (engineering docs only visible to engineering role):

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"How do I scale execution workers?\", \"user_acl\": [\"engineering\", \"public\"]}"
```

## Design Decisions

### 1. Chunk size (512 child / 1500 parent)

Child chunks optimize retrieval precision for keyword-heavy queries (error codes, SKUs). Parent chunks provide section context at generation time. Eval showed hybrid+rerank improves recall on exact-match queries vs vector-only.

### 2. Hybrid fusion (RRF k=60)

BM25 excels at exact tokens (`ERR-EXEC-503`, `SKU-CF-PRO-A`); dense retrieval handles paraphrases ("pipeline won't trigger"). RRF avoids normalizing incompatible score scales.

### 3. Refusal threshold (0.35)

Cross-encoder scores are mapped via sigmoid. Below 0.35, the system refuses rather than hallucinate — critical for out-of-scope questions in the golden eval set.

## Interview Demo Script

1. **Keyword query**: "ERR-EXEC-503" — show hybrid beats vector-only in sidebar mode switch
2. **Out of scope**: "What is the weather in Tokyo?" — show refusal + low confidence
3. **Follow-up**: Ask "What are Pro plan limits?" then "What about Free?" — show rewritten query in expander
4. **ACL**: Switch to "public" and ask about on-call procedure — should refuse/not find eng-only docs
5. **Eval report**: Open `eval/report.md` — show before/after metrics

## Project Layout

```
rag-demo/
  ingestion/       parsers, chunkers, indexer
  retrieval/       hybrid search, RRF fusion, reranker
  generation/      prompts, citations, conversation, service
  eval/            golden.json, run_eval.py, report output
  api/             FastAPI endpoints
  ui/              Streamlit demo
  data/corpus/     CloudFlow sample docs (11 files)
  configs/         settings
  scripts/         CLI utilities
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | Groq API key for LangChain ChatGroq |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model name |
| `USE_MOCK_LLM` | `false` | Extractive fallback without Groq |
| `REFUSAL_THRESHOLD` | `0.35` | Min confidence to answer |
| `VECTOR_DB_EPHEMERAL` | `false` | `true` = Chroma in RAM only; `false` = persist under `data/index/chroma` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | fastembed model (via embedder fallback) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |

## Vector DB (ChromaDB)

Dense vectors are stored in **ChromaDB** instead of raw NumPy files:

- **Persistent (default):** `data/index/chroma/` — survives restarts
- **In-memory:** set `VECTOR_DB_EPHEMERAL=true` in `.env` — vectors live in RAM only (rebuilt from `embeddings.npy` on load)

ACL metadata (`acl_public`, `acl_engineering`, `acl_hr`) is stored on each vector so Chroma can filter at query time.

## Future Work

- Optional Qdrant migration for larger scale (docker-compose included)
- RAGAS LLM-based faithfulness metrics with Groq
- Incremental re-index webhook on doc updates
- Query router (factual vs comparison vs summarization)
