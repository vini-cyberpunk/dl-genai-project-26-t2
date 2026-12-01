# `rag-mcq-solver`: Evaluation-Driven Retrieval-Augmented Generation for Multiple-Choice QA

[![CI](https://github.com/vini-cyberpunk/rag-mcq-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/vini-cyberpunk/rag-mcq-solver/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.11--3.13-blue.svg)](pyproject.toml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

> Transformed from an academic Kaggle baseline (`dl-genai-project-26-t2`) into a reproducible, CPU-compatible, evaluation-driven Hybrid RAG system with canonical leakage detection, verified retrieval qrels, structured output validation, conditional LangGraph workflows, FastAPI serving, and automated CI.

---

## 1. Project Overview

`rag-mcq-solver` answers five-option scientific and factual multiple-choice questions (`A`–`E`) by retrieving supporting Wikipedia passages via Hybrid search (FAISS dense vectors + BM25Okapi fused with Reciprocal Rank Fusion), reranking candidates with a CrossEncoder, assembling citation-tagged context windows, and ranking the top-3 options (`MAP@3`) using either hosted/local LLMs (Google Gemini, Groq, OpenAI-compatible/Ollama, HuggingFace) or a deterministic CPU-friendly CrossEncoder option scorer.

## 2. Problem Statement

Given a stem `prompt` and five candidate answers `A`–`E`, predict an ordered ranking of the three most likely options evaluated by **Mean Average Precision at 3 (`MAP@3`)**.

Auditing the original dataset (`data/raw/train.csv`, 2,000 rows) revealed two core engineering challenges:
1. **Data Leakage in Naive Splits:** The 2,000 rows expand **200 canonical questions** using synthetic prefixes, suffixes, and synonym swaps. Random splitting leaked variants across train and validation, artificially inflating TF-IDF+LR (`1.0000`) and BiLSTM (`0.9959`) scores while masking weak true generalization (`0.3855` and `0.3462` under leak-free grouped CV).
2. **Retrieval & Grounding Gaps:** STEM MCQs rely on exact acronyms (`CEERS-93316`), numerical thresholds (`0.782343 MeV`), and fine option contrasts that dense-only prompt queries and single-chunk contexts miss.

## 3. Features

- **Leak-Free Evaluation Infrastructure:** Canonical clustering + 5-fold `StratifiedGroupKFold` (`data/processed/`), 39 manually verified document-level retrieval qrels (`data/eval/retrieval_qrels.jsonl`), deterministic RAG groundedness metrics, and JSON/Markdown experiment tracking (`artifacts/experiments/`).
- **Restart-Safe Wikipedia Ingestion:** MediaWiki `httpx` client fetching full per-title plain-text extracts with scaffolding-stripped queries, exponential-backoff retries, JSONL checkpoint caching, and full document/URL provenance (`555` unique docs, `0` missed queries across 200 canonical questions).
- **Pluggable Chunking & Hybrid Retrieval:** Benchmarks four chunkers (`legacy_sentence`, `sentence_window`, `recursive_token`, `parent_child`), three dense embedders (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `intfloat/e5-small-v2`), sparse `BM25Okapi`, Reciprocal Rank Fusion (`k0=60`), and option-contrast query expansion.
- **Diverse Multi-Chunk Context & Strict Parsing:** Deduplicated, per-document-capped `[C1..Ck]` context assembly; strict JSON validation with zero silent answer fabrication during evaluation (`invalid_output_rate` and `abstention_rate` tracked explicitly).
- **Dual Workflow Orchestration:** Clean `SinglePassRAGPipeline` and calibrated conditional LangGraph `AgenticMCQWorkflow` (evidence-gated query rewriting + JSON schema repair).
- **Production Tooling:** `uv` lockfile with lean CPU PyTorch, Pydantic v2 config validation, structured logging, Typer CLI (`mcq-rag`), FastAPI service (`/health`, `/ready`, `/solve`), Dockerfile, Ruff, Mypy, and offline `pytest` suite.

## 4. Architecture Diagram

```mermaid
flowchart LR
    Q["MCQ Input (prompt + A..E)"] --> N["Query Normalizer<br/>(strip wrappers, option contrast)"]
    N --> H["Hybrid Retriever"]
    subgraph Retrieval["Hybrid Search (RRF k0=60)"]
        D["FAISS IndexFlatIP<br/>(all-MiniLM-L6-v2)"] --> RRF["Reciprocal Rank Fusion"]
        S["BM25Okapi<br/>(title + body tokens)"] --> RRF
    end
    H --> Retrieval
    RRF --> RR["CrossEncoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
    RR --> AG{"Evidence Gate<br/>(top_score < threshold?)"}
    AG -- "low evidence & retries left" --> RW["Query Rewriter<br/>(salient terms + 2x top_k)"]
    RW --> H
    AG -- "sufficient or max retries" --> CA["Context Assembler<br/>(dedup, max 2/doc, [C1..Ck])"]
    CA --> GEN["Generator / Scorer<br/>(Gemini / Groq / OpenAI-Compat / HF / CrossEncoder)"]
    GEN --> PV["JSON & Citation Verifier"]
    PV -- "invalid JSON & repair left" --> GEN
    PV -- "verified" --> OUT["Structured MCQPrediction<br/>(top3, citations, latency, tokens)"]
```

## 5. Retrieval Pipeline

1. **Wrapper Normalization:** Strips all six synthetic instruction prefixes and four trailing suffixes while preserving case-sensitive acronyms and numerical expressions.
2. **Option-Contrast Query Builder:** Extracts distinguishing non-boilerplate terms from options `A`–`E` (terms appearing in $\le 2$ choices) alongside the cleaned question.
3. **Two-Stage Hybrid Search + Rerank:** Retrieves top-20 dense FAISS candidates and top-20 sparse BM25 candidates, fuses top-15 via RRF, and scores pairs with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
4. **Context Assembly:** Selects up to 4 diverse chunks (`max_chunks_per_doc=2`, Jaccard deduplication `< 0.85`, `<= 700` words) tagged `[C1]`..`[C4]` with article titles and chunk IDs.

## 6. Technology Stack

| Layer | Implemented Stack | Purpose |
|---|---|---|
| Packaging & QA | `uv`, `hatchling`, `ruff`, `mypy`, `pytest` | Locked CPU builds, linting, strict typing, offline CI |
| Config & Contracts | `pydantic`, `pydantic-settings`, `python-dotenv`, `pyyaml` | Schema-validated YAML + `.env` settings |
| Ingestion & Chunking | `httpx`, custom splitters | Restart-safe MediaWiki fetching & 4 chunking strategies |
| Embeddings & Vector Store | `sentence-transformers`, `faiss-cpu`, `torch` (CPU) | Dense semantic encoding & `IndexFlatIP` search |
| Sparse & Reranking | `rank-bm25`, `CrossEncoder` | Exact lexical matching, RRF fusion, precision reranking |
| Orchestration | `langgraph` (`StateGraph`) | Evidence-gated query rewriting & schema repair |
| Inference Backends | `httpx` (Gemini API, OpenAI-compat/Ollama), `groq`, `transformers` (opt.), `EvidenceCrossEncoderScorer` | Hosted/local LLM generation + deterministic CPU option scoring |
| Serving & CLI | `fastapi`, `uvicorn`, `typer`, `Dockerfile` | REST API (`/health`, `/ready`, `/solve`) & CLI (`mcq-rag`) |

## 7. Repository Structure

```text
rag-mcq-solver/
├── .github/workflows/ci.yml      # Ruff + Mypy + offline pytest CI
├── configs/
│   ├── default.yaml              # CPU-fast retrieval + Gemini default config
│   └── experiments/              # Reproducible ablation presets (hybrid_agentic_cpu, bge_hybrid, legacy)
├── data/
│   ├── raw/                      # Untouched competition CSVs (train/test/sample_submission)
│   ├── processed/                # Canonical deduplicated questions & grouped splits
│   ├── eval/retrieval_qrels.jsonl# 39 directly verified document-level Wikipedia qrels
│   ├── knowledge_base/           # Gitignored Wikipedia cache + persisted FAISS/BM25 bundles
│   └── README.md                 # Data provenance, leakage audit & licensing separation
├── artifacts/experiments/        # Logged JSON runs, latency profile, comparison_report.md
├── docs/
│   ├── engineering-audit.md      # 18-item technical audit of legacy codebase
│   ├── architecture.md           # System design & failure-mode mitigations
│   ├── evaluation.md             # Grouped split, qrel & groundedness methodology
│   ├── experiments.md            # Full ablation analysis & CPU benchmarks
│   ├── implementation-report.md  # Before/after transformation summary
│   └── decisions/                # 5 Architecture Decision Records (ADRs)
├── notebooks/
│   ├── exploration/              # Original Kaggle exploration notebook
│   ├── experiments/              # Original RAG Kaggle notebook
│   └── archive/                  # Historical milestone 1-5 notebooks
├── scripts/                      # Standalone runners & latency/ablation scripts
├── src/mcq_rag/                  # Packaged source library (CLI, API, RAG core, eval)
└── tests/                        # Unit & offline integration test suite (20 tests)
```

## 8. Installation Instructions

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/vini-cyberpunk/rag-mcq-solver.git
cd rag-mcq-solver
uv sync --extra dev
```

`pyproject.toml` pins `torch` to the official CPU wheel index (`pytorch-cpu`) so development environments avoid multi-gigabyte CUDA downloads. Optional local HuggingFace causal-LM dependencies install via `uv sync --extra local-llm`.

## 9. Environment Setup

```bash
cp .env.example .env
# Edit .env to set GEMINI_API_KEY=... (for GeminiProvider), GROQ_API_KEY=... (for GroqProvider),
# or LLM_BASE_URL=http://localhost:11434/v1 (for Ollama)
```

`configs/default.yaml` configures `generation.provider: "gemini"` (`gemini-3.5-flash-lite` with 14 RPM sliding-window throttling, `RetryInfo` backoff, and automatic daily-quota failover to `gemini-3.1-flash-lite` / `gemini-flash-lite-latest`). For zero-API-key local CPU execution, pass `--config configs/experiments/hybrid_agentic_cpu.yaml` (`EvidenceCrossEncoderScorer`).

## 10. Data Preparation

Generate canonical question clusters (`C000`–`C199`) and leak-free 5-fold grouped splits in `data/processed/`:

```bash
uv run mcq-rag audit-data
```

## 11. Index Construction

Ingest Wikipedia documents (restart-safe via `wiki_cache.jsonl`) and persist the hybrid FAISS + BM25 index bundle + `manifest.json`:

```bash
uv run mcq-rag build-index
# Or rebuild from an existing documents.jsonl without hitting Wikipedia:
uv run mcq-rag build-index --documents data/knowledge_base/documents_200_canonical.jsonl
```

## 12. Evaluation Commands

```bash
# Run offline unit & integration tests, linter, and static type checks:
make qa

# Evaluate zero-API-key CPU Hybrid Agentic RAG on canonical val split:
uv run mcq-rag evaluate --config configs/experiments/hybrid_agentic_cpu.yaml --split val --experiment-id eval_val

# Evaluate closed-book baseline (retrieval disabled):
uv run mcq-rag evaluate --config configs/experiments/hybrid_agentic_cpu.yaml --split val --closed-book --experiment-id eval_closed_book

# Evaluate with Gemini hosted LLM (requires GEMINI_API_KEY in .env):
uv run mcq-rag evaluate --split val --experiment-id eval_gemini_val

# Profile CPU latency bottlenecks & run full ablation suite:
uv run python scripts/benchmark_latency.py
uv run python scripts/run_full_ablations.py
```

## 13. Prediction Commands

Generate Kaggle-formatted `ID,Prediction` CSV predictions with crash-resilient incremental caching and exact `(clean_prompt, options A..E)` deduplication (cutting 500 `test.csv` rows to 281 unique queries):

```bash
# Hosted Gemini Hybrid Agentic RAG (configs/default.yaml):
uv run mcq-rag predict --input data/raw/test.csv --output submission.csv

# Zero-API-key CPU local pipeline:
uv run mcq-rag predict \
  --input data/raw/test.csv \
  --output submission.csv \
  --config configs/experiments/hybrid_agentic_cpu.yaml
```

## 14. API Usage

Start the FastAPI inference server:

```bash
uv run mcq-rag serve --config configs/experiments/hybrid_agentic_cpu.yaml --host 0.0.0.0 --port 8000
```

Query endpoints:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready

curl -X POST http://localhost:8000/solve \
  -H "Content-Type: application/json" \
  -d '{
    "question_id": "demo-1",
    "prompt": "What is the estimated redshift of CEERS-93316 observed by JWST?",
    "options": {
      "A": "Approximately z = 6.0, corresponding to 1 billion years after the Big Bang.",
      "B": "Approximately z = 16.7, corresponding to 235.8 million years after the Big Bang.",
      "C": "Approximately z = 3.0, corresponding to 5 billion years after the Big Bang.",
      "D": "Approximately z = 10.0, corresponding to 13 billion years after the Big Bang.",
      "E": "Approximately z = 13.0, corresponding to 30 billion light-years away from Earth."
    }
  }'
```

Or run via Docker:

```bash
docker build -t rag-mcq-solver .
docker run -p 8000:8000 -v $(pwd)/data:/app/data rag-mcq-solver
```

## 15. Experimental Results

All measurements below were run on an Intel Core i3-1115G4 CPU (4 threads, no GPU, seed `42`). Full tables and hardware metadata live in [`docs/experiments.md`](docs/experiments.md).

### Non-RAG Baselines: Leakage Exposure vs. True Generalization

| Baseline | Validation Regime | MAP@3 | Top-1 Acc |
|---|---|---:|---:|
| TF-IDF + Logistic Regression | Leaked 5-fold CV (1,758 raw-dedup rows) | 1.0000 | 1.0000 |
| BiLSTM (from scratch) | Leaked 5-fold CV (1,758 raw-dedup rows) | 0.9959 | 0.9926 |
| **TF-IDF + Logistic Regression** | **Grouped 5-fold CV (2,000 rows)** | **0.3855** | **0.2235** |
| **BiLSTM (from scratch)** | **Grouped 5-fold CV (2,000 rows)** | **0.3462** | **0.1925** |
| Majority Class (`B C A`) | Canonical `val` (39) | 0.4316 | 0.2564 |

### Full 555-Document (`15,630`-Chunk) End-to-End & Retrieval Benchmarks

| Pipeline (`CrossEncoder` Option Scorer) | Split (N) | MAP@3 | Top-1 | Top-3 | Faithfulness | Rewrite Rate | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Closed-Book (0 context) | `val` (39) | 0.4530 | 0.3077 | 0.6410 | 0.0000 | 0% | 67.5 |
| Legacy Dense 1-Chunk (`prompt_only`, top-1) | `val` (39) | 0.6197 | 0.4615 | 0.8205 | 0.4516 | 0% | 1,136.8 |
| Hybrid RRF No-Rerank (4-chunk) | `val` (39) | 0.6496 | 0.5128 | 0.8205 | 0.5500 | 0% | 1,264.5 |
| Hybrid RRF + CrossEncoder Single-Pass (4-chunk) | `val` (39) | 0.6709 | 0.5385 | 0.8462 | 0.5625 | 0% | 3,102.5 |
| **Calibrated Agentic Hybrid (`threshold=2.0`)** | **`val` (39)** | **0.6838** | **0.5641** | **0.8462** | **0.5665** | **15.4%** | **1,871.8** |
| Hybrid RRF + CrossEncoder (held-out) | `test_dev` (40) | 0.6458 | 0.5250 | 0.8250 | 0.5489 | 5.0% | 5,083.8 |

### Live Hosted LLM Benchmarks (`GeminiProvider` on 555-Doc Index)

| Pipeline (`GeminiProvider`) | Split (N) | MAP@3 | Top-1 | Top-3 | Citation Valid | Rewrite Rate | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Closed-Book (`gemini-3.5-flash-lite`) | `val` (39) | 0.8974 | 0.8718 | 0.9231 | — | 0.0% | 3,495.8 |
| **Hybrid Agentic RAG (`gemini-3.5-flash-lite`)** | **`val` (39)** | **0.9573** | **0.9231** | **1.0000** | **1.0000** | 15.4% | **4,239.0** |
| Hybrid Agentic RAG (`gemini-3.1-flash-lite`) | `val` (39) | **0.9573** | **0.9231** | **1.0000** | **1.0000** | 15.4% | 22,060.6 |
| Closed-Book (`gemini-3.1-flash-lite`) | `test_dev` (40) | 0.9333 | 0.8750 | 1.0000 | — | 0.0% | 11,012.0 |
| **Hybrid Agentic RAG (`gemini-3.5-flash-lite`)** | **`test_dev` (40)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 22.5% | **3,963.3** |

- **Retrieval Qrel Highlights (Full 555-doc corpus):** Hybrid RRF (`option_contrast`) achieves **`0.9744` MRR**, **`0.9487` HitRate@1**, and **`0.9338` nDCG@5** in `5.59s` across 39 queries; `CrossEncoder` rerank-15 adds **`865.4 ms`** median/mean CPU bottleneck (`84%` of retrieval time).
- **Perturbation Consistency:** `94.87%` Top-1 agreement and `92.31%` exact Top-3 ordering agreement across paired canonical vs. wrapper/synonym-perturbed validation questions.
- **Test Submission Generation (`submission.csv`):** Validated `500/500` rows matching `data/raw/sample_submission.csv` (`0` invalid outputs backfilled, `476` served by `gemini-3.5-flash-lite` + `24` automatic daily-quota failover rows served by `gemini-3.1-flash-lite`).
- **Historical Kaggle Baseline Note:** `notebooks/experiments/rag-llm.ipynb` recorded `0.67248` Public / `0.72222` Private MAP@3 for its train-KB v1 run; the original README's `0.754` figure lacks reproducible validation provenance in the repository.

## 16. Benchmark Methodology

- Splits are grouped strictly by `canonical_id` via 5-fold `StratifiedGroupKFold` (`seed=42`).
- Retrieval metrics (`Recall@K`, `Precision@K`, `HitRate@K`, `nDCG@K`, `MRR`) deduplicate `doc_id` per query against verified document qrels.
- See [`docs/evaluation.md`](docs/evaluation.md) for complete protocol details.

## 17. Limitations

- **Groq API Key Unset:** Live hosted evaluations were executed on `GeminiProvider` (`gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`). `GroqProvider` (`llama-3.1-8b-instant` / `openai/gpt-oss-20b`) and `OpenAICompatibleProvider` are implemented and verified with unit/mock tests, but live Groq runs were not executed locally because `GROQ_API_KEY` is unset.
- **CrossEncoder CPU Bottleneck:** `cross-encoder/ms-marco-MiniLM-L-6-v2` accounts for ~84% of retrieval latency (`865 ms` per 15-pair rerank) on an Intel i3 CPU.
- **Corpus Size & Granularity:** Retrieval qrels are document-level over the 555-article Wikipedia snapshot rather than span-level offsets.
- **Remote Rename Pending Auth:** GitHub repository name `vini-cyberpunk/rag-mcq-solver` was verified available (HTTP 404), but remote renaming and push require owner GitHub authentication.

## 18. Future Development

- Optionally benchmark live `GroqProvider` / local Ollama (`qwen2.5:3b`) models alongside our Gemini and CPU baselines.
- Add ONNX Runtime / OpenVINO export for `ms-marco-MiniLM-L-6-v2` to cut CPU reranking latency below `200 ms`.
- Add span-level answer extraction highlights and automated NLI faithfulness scoring.
