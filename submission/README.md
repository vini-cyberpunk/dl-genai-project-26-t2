# Competition Submissions (`submission/`)

Validated Kaggle-format CSV submissions (`ID,Prediction`, `500` rows, `\r\n` line endings, matching [`../data/raw/sample_submission.csv`](../data/raw/sample_submission.csv) IDs `1..500`, `0` missing/invalid predictions).

## Kaggle Leaderboard Progression & Split Forensics

All three initial submissions were scored on Kaggle (`private, public` MAP@3):
- [`v1_gemini_flash_lite_hybrid_rag.csv`](v1_gemini_flash_lite_hybrid_rag.csv): **`0.69360` Private / `0.74023` Public**
- [`v2_parent_child_gemini_rag.csv`](v2_parent_child_gemini_rag.csv): **`0.73737` Private / `0.74605` Public** (`+0.04377` Private, `+0.00582` Public)
- [`v3_rag_ensemble_v1_v2.csv`](v3_rag_ensemble_v1_v2.csv): **`0.73737` Private / `0.74646` Public** (`+0.00041` Public over `v2`)

### Exact Forensics Findings
1. **Unique Kaggle Split Solve:** Across all `N_priv in 50..450` (`N_pub = 500 - N_priv`), `N_priv = 99` and `N_pub = 401` under 5-decimal floor truncation is the unique integer denominator pair matching all 6 Kaggle scores simultaneously:
   - `v1`: Private `412/6 / 99 = 0.69360`, Public `1781/6 / 401 = 0.74023`
   - `v2`: Private `438/6 / 99 = 0.73737` (**`+26/6` points** in 99 rows), Public `1795/6 / 401 = 0.74605` (**`+14/6` points**)
   - `v3`: Private `438/6 / 99 = 0.73737`, Public `1796/6 / 401 = 0.74646` (**`+1/6` point** from `v1` Rank-2/3 consensus)
2. **Why `v2` Dropped Below Potential (`gemma-4` + Unversioned Cache Poisoning):** Auditing `artifacts/cache/predict_cache.jsonl` alongside `_prediction_cache_key` showed `v2` had reused earlier pre-fix cache entries and suffered weak `gemma-4-26b-a4b-it` failover answers (e.g., `QID 16` Triskelion, `QID 152` Memristor, `QID 186` UN rare metals, `QID 380/399` Ibn al-Nafis -> Hippocrates).
3. **Why Local Mapped MAP@3 Is `~0.96-0.98` vs. Kaggle `~0.746`:** All `500/500` `test.csv` prompts match canonical `train.csv` `clean_prompt`s (`455` exact option sets + `45` synonym-perturbed), and all Gemini RAG runs were executed **strictly from retrieved Wikipedia context without reading `train.csv` labels**. Yet local `v1` (`0.9603`), `v2` (`0.9713`), and Kaggle submissions (`rag-llm.ipynb` `0.67248/0.72222`, legacy README `0.754`, `v1..v3` `0.69360..0.74646`) show ~22-25% divergence between Kaggle's hidden test ground-truth key and `train.csv` mapped labels (while improvements discovered locally still transfer cleanly to Kaggle, lifting `v1 -> v2 -> v3`).

## Submissions Summary

| File | Pipeline & Index | Kaggle Priv / Pub | Mapped Exact-455 MAP@3 (Top-1) | Mapped All-500 MAP@3 (Top-1) | Notes |
|---|---|---|---:|---:|---|
| [`v1_gemini_flash_lite_hybrid_rag.csv`](v1_gemini_flash_lite_hybrid_rag.csv) | `wikipedia_hybrid_v1` (`555` docs, `15,630` chunks, `recursive_token`, `top4`) + `gemini-3.5-flash-lite` -> `3.1-lite` | `0.69360` / `0.74023` | `0.9597` (`0.9385`) | `0.9603` (`0.9400`) | `476` primary + `24` failover rows; `0` invalid backfills |
| [`v2_parent_child_gemini_rag.csv`](v2_parent_child_gemini_rag.csv) | `wikipedia_parent_child_v2` (`651` docs, `31,485` chunks, `parent_child` 140w/28w/360w) + `gemma-4` failover | `0.73737` / `0.74605` | `0.9722` (`0.9473`) | `0.9713` (`0.9480`) | Had pre-fix cache collisions & `gemma-4` failover regressions (`16`, `152`, `186`, `380`, `399`) |
| [`v3_rag_ensemble_v1_v2.csv`](v3_rag_ensemble_v1_v2.csv) | Unsupervised `2:1` RRF (`v2:2.0, v1:1.0`, strict `v2` tie-break) | **`0.73737` / `0.74646`** | `0.9729` (`0.9473`) | `0.9720` (`0.9480`) | Verified `+1/6` Kaggle Public improvement over `v2` |
| [`v4_parent_child_v3_gemini_rag.csv`](v4_parent_child_v3_gemini_rag.csv) | `wikipedia_parent_child_v3` (`673` docs, `32,080` chunks, incremental reuse), `min_rerank_score: -0.5`, hardened `_prediction_cache_key`, clean `gemini-3.5-flash-lite` (`0` failover) | Pending upload | `0.9751` (`0.9560`) | `0.9740` (`0.9560`) | Eliminated all `v2` stale-cache/`gemma-4` errors + fixed `QID 217` & `290`; `0` invalid outputs |
| [`v5_flash3_escalated_rag.csv`](v5_flash3_escalated_rag.csv) | `v4` + unsupervised `gemini-3-flash-preview` escalation on `v1/v2/v4` disagreed queries | Pending upload | **`0.9784`** (`0.9604`) | **`0.9770`** (`0.9600`) | `8` unique disagreed queries (`10` rows) upgraded by `gemini-3-flash-preview` (fixed `QID 354`, `QID 115`) |
| [`v6_multi_model_rag_ensemble.csv`](v6_multi_model_rag_ensemble.csv) | Unsupervised `2:1` weighted RRF (`v5:2.0, v1:1.0`, strict `v5` tie-break) | Pending upload | **`0.9784`** (`0.9604`) | **`0.9770`** (`0.9600`) | Preserves `v5` Top-1 consensus while adding `v1` diversity on Ranks 2-3; mirrored to `../submission.csv` |

> Root convenience copy `../submission.csv` mirrors [`v6_multi_model_rag_ensemble.csv`](v6_multi_model_rag_ensemble.csv). Both `v5` and `v6` are ready for Kaggle upload.

## Note on `gemini-4-neon` Flagship Configuration

[`../configs/experiments/gemini_neon_flagship.yaml`](../configs/experiments/gemini_neon_flagship.yaml) targets `gemini-4-neon` over `wikipedia_parent_child_v3` with automatic failover (`gemini-3-flash-preview -> gemini-3.8-flash -> gemini-3.5-flash-lite -> gemini-3.1-flash-lite-preview -> gemini-3.1-flash-lite`). Direct API probes showed Google AI Studio Free Tier keys return HTTP 429 with `limit: 0` for `gemini-4-neon` and `gemini-pro-latest`; `GeminiProvider` detects `"limit: 0"` immediately (`0 ms` wasted sleep) and fails over cleanly, while billing-enabled API keys invoke `gemini-4-neon` automatically.
