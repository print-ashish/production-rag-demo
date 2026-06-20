# CloudFlow RAG — Complete Project Walkthrough

Production-style Retrieval-Augmented Generation (RAG) system for a fictional SaaS product (**CloudFlow**). This document explains architecture, every major component, data flow, configuration, evaluation, and how to run and discuss the project in interviews.

---

## Table of Contents

1. [What This Project Is](#1-what-this-project-is)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Project Structure](#3-project-structure)
4. [End-to-End Query Flow](#4-end-to-end-query-flow)
5. [Ingestion Pipeline](#5-ingestion-pipeline)
6. [Retrieval Pipeline](#6-retrieval-pipeline)
7. [Generation Pipeline](#7-generation-pipeline)
8. [Vector Database (ChromaDB)](#8-vector-database-chromadb)
9. [Access Control (ACL)](#9-access-control-acl)
10. [Evaluation System](#10-evaluation-system)
11. [API and UI](#11-api-and-ui)
12. [Configuration](#12-configuration)
13. [How to Run](#13-how-to-run)
14. [Design Decisions and Tradeoffs](#14-design-decisions-and-tradeoffs)
15. [Production Extensions](#15-production-extensions)
16. [Interview Cheat Sheet](#16-interview-cheat-sheet)

---

## 1. What This Project Is

**Problem:** Users need accurate answers from internal documentation without hallucination, with source citations, access control, and graceful handling of out-of-scope questions.

**Solution:** A multi-stage RAG pipeline:

| Stage | What it does |
|-------|----------------|
| **Ingestion** | Parse markdown docs → chunk → embed → index in ChromaDB + BM25 |
| **Retrieval** | Hybrid search (dense + sparse) → RRF fusion → cross-encoder rerank |
| **Generation** | Confidence gate → Groq (LangChain) → cited answer |
| **Eval** | 40-question golden set with recall, precision, refusal metrics |
| **Ops** | JSONL logs per request, FastAPI + Streamlit |

**Corpus:** 10 markdown files (~80 child chunks) covering API docs, troubleshooting, billing, security, internal engineering, HR policies, etc.

---

## 2. High-Level Architecture

```mermaid
flowchart TB
    subgraph ingest [Ingestion]
        MD[Markdown corpus] --> Parse[Parser]
        Parse --> Chunk[Parent-child chunker]
        Chunk --> Embed[fastembed ONNX]
        Embed --> Chroma[ChromaDB]
        Chunk --> BM25[BM25 index]
    end

    subgraph query [Query Path]
        Q[User question] --> Rewrite[Query rewrite]
        Rewrite --> ACL[ACL filter]
        ACL --> Dense[Chroma dense search]
        ACL --> Sparse[BM25 search]
        Dense --> RRF[RRF fusion top 20]
        Sparse --> RRF
        RRF --> Rerank[Cross-encoder rerank top 5]
        Rerank --> Gate{Confidence >= 0.35?}
        Gate -->|No| Refuse[Refuse - no LLM]
        Gate -->|Yes| Groq[Groq via LangChain]
        Groq --> Answer[Answer + citations]
    end

    subgraph ops [Operations]
        Logs[JSONL logs]
        Eval[Golden set eval]
    end

    Chroma --> Dense
    BM25 --> Sparse
    Answer --> Logs
    Eval --> query
```

**Key principle:** Optimize **recall at retrieval**, **precision at rerank**, **faithfulness at generation**.

---

## 3. Project Structure

```
rag-demo/
├── configs/
│   └── settings.py          # All env vars and defaults
├── data/
│   ├── corpus/              # Source markdown documents (10 files)
│   ├── index/               # Built index artifacts
│   │   ├── chunks.json      # All chunk text + metadata
│   │   ├── embeddings.npy   # Backup embeddings
│   │   ├── bm25.pkl         # Sparse index
│   │   └── chroma/          # ChromaDB persistent storage
│   └── logs/
│       └── requests.jsonl   # Per-request observability logs
├── ingestion/
│   ├── parser.py            # Metadata extraction, section splitting
│   ├── chunker.py           # Parent-child chunking
│   ├── embedder.py          # fastembed / TF-IDF fallback
│   ├── vector_store.py      # ChromaDB wrapper + ACL filters
│   └── indexer.py           # Orchestrates full ingest
├── retrieval/
│   ├── hybrid.py            # Dense + BM25 search
│   ├── fusion.py            # RRF score fusion
│   ├── reranker.py          # Cross-encoder rerank (fastembed ONNX)
│   └── pipeline.py          # Retrieval mode orchestration
├── generation/
│   ├── conversation.py      # Multi-turn memory + query rewrite
│   ├── generator.py         # Prompt, citations, refusal gate
│   ├── llm.py               # Groq via LangChain ChatGroq
│   ├── logging_utils.py     # JSONL request logger
│   └── service.py           # RAGService — ties everything together
├── eval/
│   ├── golden.json          # 40 test questions + expected doc IDs
│   ├── run_eval.py          # Offline evaluation runner
│   ├── report.md            # Generated metrics table
│   └── report.json          # Generated metrics JSON
├── api/
│   └── main.py              # FastAPI REST server
├── ui/
│   └── app.py               # Streamlit chat interface
├── scripts/
│   └── ingest.py            # CLI to build index
├── .streamlit/
│   └── config.toml          # Streamlit theme + file watcher config
├── .env.example             # Environment variable template
├── requirements.txt
├── docker-compose.yml       # Optional Qdrant (future migration)
└── README.md
```

---

## 4. End-to-End Query Flow

Example: user asks **"How do I fix ERR-EXEC-503?"**

### Step 1 — Query rewrite (if follow-up)

- First message: query passes through unchanged.
- Follow-up like *"What about Free?"* → Groq rewrites to standalone query using conversation history.

**File:** `generation/conversation.py`

### Step 2 — ACL filter

- Public user → only chunks with `acl_public: true` in Chroma metadata.
- Engineering user → `acl_engineering` + `acl_public`.

**Files:** `retrieval/hybrid.py`, `ingestion/vector_store.py`

### Step 3 — Dense search (ChromaDB)

- Embed query with fastembed (same model as ingestion).
- Cosine similarity search in Chroma → top 20 chunk IDs.

### Step 4 — Sparse search (BM25)

- Keyword match on token overlap → top 20 chunk IDs.
- Strong on exact codes like `ERR-EXEC-503`, SKUs.

### Step 5 — RRF fusion

- Merge both ranked lists using Reciprocal Rank Fusion:

```
score(chunk) += 1 / (60 + rank + 1)   for each list
```

- Output: fused top 20 candidates.

**File:** `retrieval/fusion.py`

### Step 6 — Cross-encoder rerank

- For each of 20 candidates: model reads `(query, chunk_text)` jointly.
- Scores all pairs → sort → keep top 5.

**Model:** `Xenova/ms-marco-MiniLM-L-6-v2` (ONNX via fastembed)

**File:** `retrieval/reranker.py`

### Step 7 — Confidence gate

```python
confidence = sigmoid(max(rerank_scores))   # 0 to 1
if confidence < 0.35:
    return "I don't have enough information..."   # NO Groq call
```

**File:** `generation/generator.py`

### Step 8 — LLM generation (Groq)

- System prompt: answer only from context, cite sources, don't invent facts.
- User message: top 5 chunks + original question.
- Model: `llama-3.3-70b-versatile` via LangChain `ChatGroq`.

**Files:** `generation/generator.py`, `generation/llm.py`

### Step 9 — Log and respond

- JSONL log: query, rewritten query, chunk IDs, scores, latency, refused flag.
- UI shows answer, source cards, confidence, debug expander.

**Files:** `generation/logging_utils.py`, `ui/app.py`

---

## 5. Ingestion Pipeline

Triggered by: `python scripts/ingest.py --force`

### 5.1 Parse documents

**Input:** Markdown files in `data/corpus/`

Each file has metadata headers:

```markdown
**doc_id:** cf-billing-faq
**updated_at:** 2025-09-01
**acl_tags:** public
```

**Parser actions:**
- Extract `doc_id`, `updated_at`, `acl_tags` via regex
- Split document by `##` headers into sections
- Build a `Document` object

**File:** `ingestion/parser.py`

### 5.2 Chunk documents (parent-child)

For each section:

```
Section (PARENT chunk, up to 1500 words)
  ├── Child chunk 0 (512 words)
  ├── Child chunk 1 (512 words, 64 word overlap)
  └── ...
```

| Chunk type | Purpose |
|------------|---------|
| **Child** | Used for search (embedded, in Chroma, in BM25) |
| **Parent** | Section-level context (stored in chunks.json for future use) |

Metadata copied to every chunk: `doc_id`, `updated_at`, `acl_tags`, `section`.

**File:** `ingestion/chunker.py`

**Result:** ~160 chunks (80 child + 80 parent) from 10 documents.

### 5.3 Embed child chunks

- Primary: **fastembed** (ONNX, `BAAI/bge-small-en-v1.5`)
- Fallback: TF-IDF (no neural net, last resort)
- Skips sentence-transformers on Python 3.14+ (PyTorch instability)

**File:** `ingestion/embedder.py`

### 5.4 Index vectors in ChromaDB

- Upsert child chunks with embeddings + metadata
- Metadata includes: `doc_id`, `section`, `acl_public`, `acl_engineering`, `acl_hr`

**File:** `ingestion/vector_store.py`

### 5.5 Build BM25 index

- Tokenize all child chunk texts
- Build `BM25Okapi` in-memory index
- Saved to `data/index/bm25.pkl`

**File:** `ingestion/indexer.py`

### 5.6 Persist artifacts

| File | Contents |
|------|----------|
| `chunks.json` | All chunks (parent + child) with full metadata |
| `embeddings.npy` | Numpy backup of vectors |
| `bm25.pkl` | Pickled BM25 index |
| `embedder.txt` | Which embedder was used |
| `data/index/chroma/` | ChromaDB persistent storage |

---

## 6. Retrieval Pipeline

Three modes (switchable in UI sidebar):

| Mode | Dense | BM25 | RRF | Rerank |
|------|-------|------|-----|--------|
| `vector_only` | Yes | No | No | Yes |
| `hybrid` | Yes | Yes | Yes | No |
| `hybrid_rerank` | Yes | Yes | Yes | Yes |

**Default / recommended:** `hybrid_rerank`

### 6.1 Why hybrid search?

| Method | Good at | Bad at |
|--------|---------|--------|
| **Dense (vectors)** | Paraphrases, semantic similarity | Exact error codes, SKUs |
| **BM25 (keywords)** | Exact tokens, codes, IDs | Paraphrased questions |
| **Hybrid + RRF** | Both | Slightly more complex |

### 6.2 RRF explained

Cannot add BM25 score (0–10) + cosine score (0–1) directly.

RRF uses **rank position** only:

```
For each ranked list:
  rank 0 (1st place) → 1/(60+0+1) = 1/61 ≈ 0.0164
  rank 1 (2nd place) → 1/62
  ...

Total score = sum across all lists
Chunks appearing in BOTH lists get boosted
```

### 6.3 Cross-encoder reranker

**Bi-encoder (retrieval):** embed query and chunk separately → fast, approximate.

**Cross-encoder (rerank):** feed `[query + chunk]` together → slow, accurate.

Runs on top 20 only (not full corpus). Outputs raw logit scores (unbounded, can be negative).

**Why rerank?** Hybrid casts wide net (recall). Reranker picks best 5 for LLM (precision).

### 6.4 Key settings

| Setting | Default | Meaning |
|---------|---------|---------|
| `hybrid_top_k` | 20 | Candidates after RRF |
| `final_top_k` | 5 | Chunks sent to LLM |
| `rrf_k` | 60 | RRF dampening constant |

---

## 7. Generation Pipeline

### 7.1 Confidence gate (before LLM)

```python
raw = max(rerank_score for top 5 chunks)
confidence = 1 / (1 + exp(-raw))   # sigmoid → 0 to 1

if confidence < 0.35:
    refuse()   # Groq is NOT called
else:
    call_groq(all 5 chunks)
```

**Important:** All-or-nothing — pass all 5 chunks or refuse entirely. Not per-chunk filtering.

### 7.2 System prompt rules

1. Answer ONLY from provided context
2. Cite inline as `[doc_id: section]`
3. Say "I don't know" if context insufficient
4. Don't invent error codes, prices, policies
5. Note conflicts if sources disagree

### 7.3 Groq integration

```python
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=...,
    temperature=0.1,
)
```

LangChain used as thin provider wrapper — easy to swap models.

**File:** `generation/llm.py`

### 7.4 Multi-turn query rewrite

Follow-up: *"What about Free?"* after asking about Pro pricing.

Groq rewrites to: *"CloudFlow Free tier pricing and limits"*

Retrieval runs on **rewritten** query, not raw follow-up.

**File:** `generation/conversation.py`

---

## 8. Vector Database (ChromaDB)

### Why Chroma?

- Proper vector DB with metadata filtering (ACL)
- Persistent or in-memory modes
- Better production story than raw NumPy files

### Modes

| Mode | Config | Behavior |
|------|--------|----------|
| **Persistent** | `VECTOR_DB_EPHEMERAL=false` | Saved under `data/index/chroma/` |
| **In-memory** | `VECTOR_DB_EPHEMERAL=true` | RAM only; rebuilt from `embeddings.npy` on load |

### What's stored per vector

```json
{
  "id": "chunk_id_hash",
  "embedding": [0.12, -0.34, ...],
  "document": "chunk text...",
  "metadata": {
    "doc_id": "cf-troubleshooting",
    "section": "Common Errors",
    "acl_public": true,
    "acl_engineering": false,
    "acl_hr": false
  }
}
```

### Incremental updates (production pattern)

When one document updates:

```
1. DELETE all Chroma vectors where doc_id = "cf-billing-faq"
2. Re-chunk and re-embed ONLY that document
3. UPSERT new vectors
4. Remove old chunks from chunks.json
5. Rebuild BM25 from remaining child chunks (cheap at <10K scale)
```

Full reindex only needed for embedding model changes or schema migrations.

---

## 9. Access Control (ACL)

Documents tagged in markdown:

```markdown
**acl_tags:** public          # everyone
**acl_tags:** engineering     # internal runbook
**acl_tags:** hr              # HR policies
```

### How filtering works

| User role | Sees chunks with |
|-----------|------------------|
| Public (default) | `acl_public: true` |
| Engineering | `acl_engineering` OR `acl_public` |
| HR | `acl_hr` OR `acl_public` |

- **Chroma:** metadata filter at dense search time
- **BM25:** Python loop filters eligible chunks before scoring

**Security principle:** Filter at retrieval, not post-generation. LLM never sees unauthorized chunks.

---

## 10. Evaluation System

### Golden set

**File:** `eval/golden.json` — 40 questions

| Category | Example | Count |
|----------|---------|-------|
| Keyword | `ERR-AUTH-401` | several |
| Factual | "How much does Pro cost?" | many |
| Out-of-scope | "Weather in Tokyo?" | 2 |
| Typo | `cf deploy comand not workng` | 1 |
| Multi-hop | "Compare Free and Pro limits" | several |
| ACL | HR/engineering questions | several |
| Vague | "Tell me about it" | 1 |

Each entry has:
```json
{
  "question": "...",
  "expected_doc_ids": ["cf-troubleshooting", "cf-api-reference"],
  "out_of_scope": false
}
```

### Metrics

| Metric | What it measures |
|--------|------------------|
| **Context Recall** | Did retrieved chunks include expected doc IDs? |
| **Context Precision** | Of retrieved doc IDs, how many were relevant? |
| **Refusal Accuracy** | Correct refuse/answer decisions |
| **Avg Confidence** | Mean sigmoid confidence across questions |
| **Avg Latency** | End-to-end time (hybrid_rerank mode) |

### How recall/precision are calculated

```
Top 5 chunks → unique doc_ids retrieved
Compare to expected_doc_ids from golden.json

recall    = |expected ∩ retrieved| / |expected|
precision = |expected ∩ retrieved| / |retrieved|
```

### Refusal scoring

```
Out-of-scope question + refused     → 1 (correct)
Out-of-scope question + answered    → 0 (hallucination risk)
In-scope question + answered        → 1 (correct)
In-scope question + refused         → 0 (false refusal)
```

### Run eval

```powershell
python eval/run_eval.py
# or
python -m eval.run_eval
```

Output: `eval/report.md`, `eval/report.json`

### Sample results

| Mode | Recall | Precision | Refusal |
|------|--------|-----------|---------|
| vector_only | 90% | 31.5% | 77.5% |
| hybrid | 82.5% | 29.5% | 95% |
| hybrid_rerank | 90% | 31% | 77.5% |

---

## 11. API and UI

### FastAPI

```powershell
python -m api.main
# → http://localhost:8000/docs
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Status, chunk count, Chroma vector count |
| `/ask` | POST | Ask a question |
| `/reindex` | POST | Rebuild full index |

**Example request:**

```json
POST /ask
{
  "question": "What is ERR-AUTH-401?",
  "retrieval_mode": "hybrid_rerank",
  "user_acl": null,
  "conversation_id": "optional-uuid"
}
```

### Streamlit UI

```powershell
streamlit run ui/app.py
```

Features:
- Chat interface with history
- Sidebar: retrieval mode, ACL role, example questions
- Source cards with rerank scores
- Confidence, latency metrics
- Debug expander (original vs rewritten query)

---

## 12. Configuration

**File:** `.env` (copy from `.env.example`)

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | Groq API key for LLM |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `USE_MOCK_LLM` | `false` | Skip Groq, use extractive fallback |
| `LLM_TEMPERATURE` | `0.1` | Low for factual answers |
| `LLM_MAX_TOKENS` | `700` | Max generation tokens |
| `REFUSAL_THRESHOLD` | `0.35` | Min confidence to call LLM |
| `VECTOR_DB_EPHEMERAL` | `false` | Chroma in-memory vs persistent |
| `HYBRID_TOP_K` | `20` | Candidates before rerank |
| `FINAL_TOP_K` | `5` | Chunks sent to LLM |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedder config name |
| `RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Cross-encoder model |

All settings loaded via `pydantic-settings` in `configs/settings.py`.

---

## 13. How to Run

### First-time setup

```powershell
cd rag-demo
python -m venv .venv
.\.venv\Scripts\Activate
pip install -r requirements.txt

copy .env.example .env
# Add your GROQ_API_KEY to .env
```

### Build index

```powershell
python scripts\ingest.py --force
```

Expected output:
```
Indexed 160 chunks (80 child, 80 parent)
Done. Chroma collection: 80 vectors.
```

### Start UI

```powershell
streamlit run ui\app.py
```

### Start API

```powershell
python -m api.main
```

### Run evaluation

```powershell
python eval\run_eval.py
```

---

## 14. Design Decisions and Tradeoffs

### Why parent-child chunking (512 / 1500)?

- Child chunks: precise retrieval for keyword-heavy queries
- Parent chunks: section context for generation
- Overlap 64 words: avoids cutting sentences mid-thought

### Why RRF k=60?

Standard default from IR literature. Robust without tuning weights between BM25 and dense scores.

### Why refusal threshold 0.35?

Hyperparameter tuned on golden set — not an industry standard. Lower = more answers (more hallucination risk). Higher = more false refusals. Would sweep {0.2, 0.35, 0.5} on production golden set.

### Why fastembed over sentence-transformers?

ONNX runtime — no PyTorch dependency. Works on Python 3.14/Windows where PyTorch cross-encoder crashed.

### Why Groq + LangChain?

- Groq: fast, cheap inference for grounded summarization
- LangChain: thin `ChatGroq` wrapper — swap providers without rewriting generation

### Known tradeoffs in current demo

| Tradeoff | Detail |
|----------|--------|
| Reranker inflates confidence | hybrid_rerank has lower refusal accuracy (77.5%) vs hybrid alone (95%) |
| Small corpus | 10 docs — eval metrics don't generalize to production scale |
| BM25 rebuild on update | No native delete in rank_bm25 — rebuild from chunk list (cheap at this scale) |
| Eval is retrieval-only | No RAGAS faithfulness or answer correctness yet |

---

## 15. Production Extensions

What you'd add before real deployment:

| Feature | Why |
|---------|-----|
| `reindex_document(doc_id)` | Incremental updates without full reindex |
| RAGAS faithfulness eval | Measure if LLM answer is grounded in chunks |
| Multi-query retrieval | Better multi-hop ("compare A vs B") |
| OpenSearch for BM25 | Native delete-by-doc_id at scale |
| Query router | Different retrieval params for factual vs compare vs summarize |
| Auth + rate limits | API security |
| OpenTelemetry tracing | Distributed tracing across services |
| Embedding model versioning | Blue-green index swap on model change |
| Human feedback loop | Thumbs down → golden set growth |

---

## 16. Interview Cheat Sheet

### 30-second pitch

> "I built a production-style docs Q&A system with hybrid retrieval — ChromaDB plus BM25 fused with RRF, cross-encoder reranking, Groq generation via LangChain, citation-backed answers, ACL filtering, confidence-based refusal, and a 40-question golden eval harness with JSONL observability."

### Whiteboard in 3 minutes

```
Ingest → chunk → embed → Chroma + BM25
Query  → rewrite → hybrid → RRF → rerank → gate → Groq → cite
Eval   → golden set recall/precision/refusal
Ops    → JSONL logs per request
```

### Key phrases

- "Recall at retrieval, precision at rerank, faithfulness at generation"
- "RAG is search + grounding, not prompt engineering only"
- "Filter ACL at retrieval, not post-generation"
- "Refuse before LLM when retrieval confidence is low"
- "Every config change goes through the golden eval set first"

### Common questions — one-liners

| Question | Answer |
|----------|--------|
| Why not vector-only? | Misses exact error codes and SKUs |
| Why rerank? | Hybrid finds candidates; reranker picks best 5 for LLM |
| Why RRF not weighted sum? | BM25 and cosine scores aren't comparable |
| Why 0.35 threshold? | Tunable hyperparameter on golden set, not a standard |
| One doc updated? | Delete by doc_id in Chroma, re-embed that doc only, rebuild BM25 |
| Why BM25 rebuild not delete? | rank_bm25 has no incremental delete; rebuild is ms at our scale |
| Biggest weakness? | Eval is retrieval-only on 10-doc corpus; no RAGAS faithfulness yet |

### Demo script for interviews

1. **Keyword query:** `ERR-EXEC-503` — show hybrid_rerank sources
2. **Out-of-scope:** "Weather in Tokyo" — show refusal + low confidence
3. **ACL:** public user asks engineering on-call question — weak/no results
4. **Follow-up:** ask Pro pricing, then "What about Free?" — show rewritten query in debug
5. **Eval report:** open `eval/report.md` — explain recall vs refusal tradeoff

---

## Quick Reference — File to Responsibility

| File | Responsibility |
|------|------------------|
| `ingestion/parser.py` | Read markdown, extract metadata, split sections |
| `ingestion/chunker.py` | Parent-child chunking |
| `ingestion/embedder.py` | fastembed / TF-IDF embedding |
| `ingestion/vector_store.py` | ChromaDB upsert, search, ACL filter |
| `ingestion/indexer.py` | Full ingest orchestration |
| `retrieval/hybrid.py` | Dense + BM25 search |
| `retrieval/fusion.py` | RRF fusion |
| `retrieval/reranker.py` | Cross-encoder rerank |
| `retrieval/pipeline.py` | Mode orchestration |
| `generation/conversation.py` | Multi-turn + query rewrite |
| `generation/generator.py` | Prompt, gate, citations |
| `generation/llm.py` | Groq via LangChain |
| `generation/service.py` | End-to-end RAGService |
| `eval/run_eval.py` | Offline evaluation |
| `api/main.py` | REST API |
| `ui/app.py` | Streamlit chat UI |

---

*Built as an interview-ready production RAG demo. Corpus: CloudFlow fictional SaaS documentation.*
