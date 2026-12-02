# Evaluation Methodology

## 1. Preventing Data Leakage via Canonical Grouping

An audit of `data/raw/train.csv` (2,000 rows) showed that the competition dataset expands **200 canonical questions** using 6 prefix wrappers, 4 suffix wrappers, and synonym substitutions (cluster sizes 3–21, median 10, zero label disagreement within clusters, maximum inter-cluster Jaccard similarity `0.3000`).

To measure real generalization rather than memorization:
- All rows are assigned a deterministic `canonical_id` (`C000`–`C199`).
- Splitting uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `canonical_id`, producing zero-overlap canonical splits:
  - `train`: 121 canonical questions (`1,206` augmented rows)
  - `val`: 39 canonical questions (`396` augmented rows)
  - `test_dev`: 40 canonical questions (`398` augmented rows)
- `data/raw/test.csv` contains no ground-truth labels and is excluded from all validation and hyperparameter selection.

## 2. Historical Benchmark Provenance (`0.754` vs. Validated Runs)

- **Historical Kaggle Notebook Claims:**
  - `notebooks/exploration/dl-23f3002456-notebook-t22026.ipynb` reported `1.0` F1 / `1.0` MAP@3 for TF-IDF + Logistic Regression and `1.0000` Val Accuracy for BiLSTM. Controlled re-evaluation confirms those scores stemmed from ungrouped row splitting across duplicate question clusters.
  - `notebooks/experiments/rag-llm.ipynb` explicitly records `Agentic RAG v1 (train KB only)` scoring **0.67248 Public MAP@3** / **0.72222 Private MAP@3** on Kaggle. The `0.754` figure in the original `README.md` lacks an accompanying local validation run, config, or logged output cell in the repository and is preserved solely as an unverified historical leaderboard note.

## 3. Retrieval Evaluation Protocol

Retrieval is evaluated against `data/eval/retrieval_qrels.jsonl` (39 canonical validation questions with document-level Wikipedia ground truth verified by direct inspection of corpus passages):

- **Metrics:** `Recall@K`, `Precision@K`, `HitRate@K`, `nDCG@K` ($K \in \{1, 3, 5, 10, 15\}$), and `MRR`.
- **Deduplication Rule:** Ranked chunk outputs are deduplicated by `doc_id` preserving first-seen rank order so multiple chunks from the same article cannot artificially inflate `Precision@K` or `nDCG@K`.

## 4. Answer Ranking & Reliability Metrics

- **Primary Competition Metric (`MAP@3`):** For single-target five-option MCQ over unique top-3 predictions $(p_1, p_2, p_3)$:
  $$\text{MAP@3} = \frac{1}{N}\sum_{i=1}^{N} \sum_{r=1}^{3} \frac{\mathbb{I}[p_{i,r} = y_i]}{r}$$
- **Additional Metrics:** `Top-1 Accuracy`, `Top-3 Accuracy`, `Invalid Output Rate`, `Abstention Rate`, `Mean Citation Validity`, `Query Rewrite Rate`, `Mean/P50/P95 Latency (ms)`, `Token Consumption`, and `Estimated API Cost (USD)`.
- **No Silent Backfill Policy:** During evaluation, unparseable outputs receive `0.0` and increment `invalid_output_rate`. Deterministic 3-letter backfill (`format_top3(..., backfill_for_submission=True)`) is restricted strictly to final competition CSV export.

## 5. RAG Groundedness Evaluation & RAGAS Tradeoffs

`src/mcq_rag/evaluation/rag_eval.py` computes deterministic reference-free metrics:
- `faithfulness_lexical_support` — content-token support of the top-1 option + rationale inside assembled chunks.
- `context_relevance_coverage` — salient question term coverage in retrieved context.
- `answer_relevance_overlap` — overlap between question terms and top-ranked choice + rationale.
- `citation_groundedness` — fraction of `[Ck]` citations present in the supplied context.

**Why deterministic evaluators instead of RAGAS?** Standard RAGAS pipelines depend on external LLM judges, which add API cost, non-determinism, and judge bias, and cannot run offline on CPU hardware. Deterministic groundedness checks run reproducibly offline in milliseconds, though they capture surface lexical support rather than deep NLI paraphrase entailment.
