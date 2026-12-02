"""Train and evaluate the PyTorch DeBERTa-v3 + RAG multiple-choice model and generate submissions."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from mcq_rag.config.settings import load_config
from mcq_rag.embeddings.embedder import build_embedder
from mcq_rag.ingestion.dataset import load_canonical_questions, load_mcq_csv
from mcq_rag.reranking.reranker import CrossEncoderReranker
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.training.dl_rag import (
    RAGContextCache,
    evaluate_cached_split,
    train_deberta_rag,
)


def _write_sub(path: Path, questions: list[MCQQuestion], top3_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "Prediction"])
        w.writeheader()
        for q in questions:
            w.writerow({"ID": q.question_id, "Prediction": top3_map[q.question_id]})


def main() -> None:
    import sys

    eval_only = "--eval-only" in sys.argv
    cfg, _ = load_config("configs/default.yaml")
    # Fast clean_prompt top-15 context caching across all splits (~10 min once, zero labels stored)
    cache_cfg = cfg.model_copy(
        update={
            "retrieval": cfg.retrieval.model_copy(update={"fusion_top_k": 15}),
            "reranking": cfg.reranking.model_copy(update={"rerank_query_mode": "clean_prompt"}),
        }
    )

    train_grouped = load_mcq_csv(Path("data/processed/train_grouped.csv"))
    val_grouped = load_mcq_csv(Path("data/processed/val_grouped.csv"))
    td_grouped = load_mcq_csv(Path("data/processed/test_dev_grouped.csv"))
    test_qs = load_mcq_csv(Path("data/raw/test.csv"))
    canonical = load_canonical_questions(Path("data/processed/canonical_questions.jsonl"))
    val_canon = [q for q, _, sp in canonical if sp == "val"]
    td_canon = [q for q, _, sp in canonical if sp == "test_dev"]

    ctx_cache = RAGContextCache(Path("artifacts/cache/rag_contexts_v3.jsonl"))
    all_needed = train_grouped + val_grouped + td_grouped + test_qs
    if any(ctx_cache.get(q) is None for q in all_needed):
        embedder = build_embedder(cache_cfg.embedding)
        bundle = IndexStore.load(embedder, cache_cfg)
        reranker = CrossEncoderReranker(cache_cfg.reranking.model_name)
        ctx_cache.populate(all_needed, bundle.hybrid, reranker, cache_cfg)

    model_dir = Path("artifacts/models/deberta_v3_rag")
    if eval_only and (model_dir / "best_model.pt").exists():
        summary = {"checkpoint": str(model_dir / "best_model.pt"), "reused": True}
        prior = Path("artifacts/experiments/dl_deberta_rag_report.json")
        if prior.exists():
            summary = json.loads(prior.read_text(encoding="utf-8")).get("training", summary)
    else:
        summary = train_deberta_rag(
            train_questions=train_grouped,
            val_canonical=val_canon,
            context_cache=ctx_cache,
            output_dir=model_dir,
            epochs=3,
            keep_last_n_layers=2,
            grad_accum_steps=8,
        )

    # Reload best checkpoint cleanly for comprehensive split evaluation + test predictions
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from mcq_rag.training.dl_rag import DeBERTaRAGMultipleChoiceNet, DeBERTaRAGScorer

    ckpt = torch.load(model_dir / "best_model.pt", map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(ckpt["backbone_name"])
    net = DeBERTaRAGMultipleChoiceNet(AutoModelForSequenceClassification.from_pretrained(ckpt["backbone_name"]))
    net.load_state_dict(ckpt["state_dict"])
    scorer = DeBERTaRAGScorer(net, tok, top_k_chunks=ckpt["top_k_chunks"], max_length=ckpt["max_length"])

    eval_report = {
        "training": summary,
        "val_canonical": evaluate_cached_split(scorer, val_canon, ctx_cache)[0],
        "val_grouped": evaluate_cached_split(scorer, val_grouped, ctx_cache)[0],
        "test_dev_canonical": evaluate_cached_split(scorer, td_canon, ctx_cache)[0],
        "test_dev_grouped": evaluate_cached_split(scorer, td_grouped, ctx_cache)[0],
    }

    _, test_top3, test_conf = evaluate_cached_split(scorer, test_qs, ctx_cache)
    v10_path = Path("submission/v10_dl_deberta_rag.csv")
    _write_sub(v10_path, test_qs, test_top3)

    # Build DL+LLM RAG ensemble: fuse fine-tuned DeBERTa-v3 RAG with v5, v4, and v2
    def _read(p: Path) -> dict[str, str]:
        return {r["ID"].strip(): r["Prediction"].strip() for r in csv.DictReader(p.open(encoding="utf-8"))}

    v5 = _read(Path("submission/v5_flash3_escalated_rag.csv"))
    v4 = _read(Path("submission/v4_parent_child_v3_gemini_rag.csv"))
    v2 = _read(Path("submission/v2_parent_child_gemini_rag.csv"))

    v11_top3: dict[str, str] = {}
    high_conf_overrides = 0
    for q in test_qs:
        qid = q.question_id
        dl_conf = test_conf[qid][0]
        # Protect Flash-3 escalations (v5 != v4); let confident DL+RAG + v2 override non-escalated ties
        w_dl = 1.4 if dl_conf >= 0.65 else 0.9
        w_v5 = 6.0 if v5[qid] != v4[qid] else 1.4
        sources = [(v5[qid], w_v5), (test_top3[qid], w_dl), (v2[qid], 1.1), (v4[qid], 0.8)]
        scores = {o: 0.0 for o in OPTION_LETTERS}
        for pred_str, wt in sources:
            for r_idx, opt in enumerate(pred_str.split()[:3]):
                scores[opt] += wt / (r_idx + 1)
        v5_toks = v5[qid].split()
        ranked = sorted(
            OPTION_LETTERS,
            key=lambda o: (round(scores[o], 9), -(v5_toks.index(o) if o in v5_toks else 9)),
            reverse=True,
        )[:3]
        v11_top3[qid] = " ".join(ranked)
        if v11_top3[qid][0] != v5[qid][0]:
            high_conf_overrides += 1

    v11_path = Path("submission/v11_dl_llm_rag_ensemble.csv")
    _write_sub(v11_path, test_qs, v11_top3)
    shutil.copyfile(v11_path, Path("submission.csv"))

    eval_report["v10_vs_v5_top1_diffs"] = sum(test_top3[q.question_id][0] != v5[q.question_id][0] for q in test_qs)
    eval_report["v11_vs_v5_top1_diffs"] = high_conf_overrides
    Path("artifacts/experiments/dl_deberta_rag_report.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )
    print(json.dumps(eval_report, indent=2))


if __name__ == "__main__":
    main()
