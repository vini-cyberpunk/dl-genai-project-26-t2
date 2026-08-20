# Smart MCQ Solver — Agentic RAG Pipeline

An end-to-end agentic multiple-choice question answering system built with LangChain and LangGraph, achieving **0.754 MAP@3** on the Kaggle Smart MCQ Solver Challenge.

## Architecture

```
User Query
    │
    ▼
[LangGraph StateGraph Agent]
    │
    ├── retrieve_node    → FAISS dense retrieval (BAAI/bge-small-en-v1.5)
    ├── rerank_node      → CrossEncoder re-ranking (ms-marco-MiniLM-L-6-v2)
    ├── generate_node    → LLM answer generation (Qwen2.5-3B-Instruct)
    └── confidence_check → retry if low confidence, else finalize
```

## Tech Stack

- **LangGraph** — Agentic StateGraph with conditional retry loop
- **LangChain** — RAG chain orchestration
- **FAISS** — Dense vector retrieval
- **SentenceTransformers** — BAAI/bge-small-en-v1.5 embeddings
- **CrossEncoder** — ms-marco-MiniLM-L-6-v2 reranker
- **Qwen2.5-3B-Instruct** — Answer generation LLM
- **BiLSTM** — Custom sequence model (from scratch)

## Project Structure

```
├── src/
│   ├── ingestion/       # Data loading and preprocessing
│   ├── retrieval/       # Embedder, FAISS retriever, CrossEncoder reranker
│   ├── chains/          # LangChain RAG chain
│   ├── graph/           # LangGraph MCQ agent
│   └── utils/           # Helper functions
├── configs/
│   └── config.yaml      # All hyperparameters and paths
├── scripts/
│   └── build_index.py   # One-time FAISS index builder
├── data/
│   ├── raw/             # Original CSVs
│   ├── processed/       # Cleaned data
│   └── knowledge_base/  # Wikipedia KB, chunks, embeddings
└── main.py              # Entry point
```

## Setup

```bash
git clone https://github.com/yourusername/dl-genai-project-26-t2
cd dl-genai-project-26-t2
pip install -r requirements.txt
cp .env.example .env
```

## Usage

```bash
# Step 1: Build knowledge base and FAISS index (one-time)
python scripts/build_index.py

# Step 2: Run agentic predictions
python main.py
```

## Results

| Model | MAP@3 |
|---|---|
| TF-IDF + Logistic Regression | baseline |
| BiLSTM (from scratch) | improved |
| Agentic RAG (LangGraph + Qwen2.5) | **0.754** |
