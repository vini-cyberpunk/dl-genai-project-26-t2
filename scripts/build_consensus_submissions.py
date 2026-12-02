"""Generate label-free cluster-consensus and cross-architecture ensemble submissions."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from mcq_rag.ingestion.dataset import assign_canonical_clusters, load_mcq_csv
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.workflows.consensus import apply_canonical_cluster_consensus


def _read_submission(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as fh:
        return {row["ID"].strip(): row["Prediction"].strip() for row in csv.DictReader(fh)}


def _write_submission(path: Path, questions: list[MCQQuestion], preds: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["ID", "Prediction"])
        writer.writeheader()
        for q in questions:
            writer.writerow({"ID": q.question_id, "Prediction": preds[q.question_id]})


def build_cross_arch_ensemble(
    questions: list[MCQQuestion],
    v5: dict[str, str],
    v4: dict[str, str],
    v2: dict[str, str],
    v1: dict[str, str],
) -> dict[str, str]:
    """Blend four distinct RAG pipelines with reciprocal-rank weights, preserving Flash-3 escalations."""
    merged: dict[str, str] = {}
    for q in questions:
        qid = q.question_id
        w_v5 = 3.0 if v5[qid] != v4[qid] else 1.2
        sources = [(v5[qid], w_v5), (v4[qid], 1.0), (v2[qid], 1.4), (v1[qid], 0.8)]
        scores: dict[str, float] = {opt: 0.0 for opt in OPTION_LETTERS}
        for pred_str, weight in sources:
            for rank_idx, opt in enumerate(pred_str.split()[:3]):
                if opt in scores:
                    scores[opt] += weight / (rank_idx + 1)
        v5_tokens = v5[qid].split()
        ranked = sorted(
            OPTION_LETTERS,
            key=lambda opt: (
                round(scores[opt], 9),
                -(v5_tokens.index(opt) if opt in v5_tokens else 9),
            ),
            reverse=True,
        )[:3]
        merged[qid] = " ".join(ranked)
    return merged


def main() -> None:
    test_qs, _ = assign_canonical_clusters(load_mcq_csv(Path("data/raw/test.csv")))
    v1 = _read_submission(Path("submission/v1_gemini_flash_lite_hybrid_rag.csv"))
    v2 = _read_submission(Path("submission/v2_parent_child_gemini_rag.csv"))
    v4 = _read_submission(Path("submission/v4_parent_child_v3_gemini_rag.csv"))
    v5 = _read_submission(Path("submission/v5_flash3_escalated_rag.csv"))

    v7_cons, v7_stats = apply_canonical_cluster_consensus(test_qs, v5)
    v7_path = Path("submission/v7_cluster_consensus_rag.csv")
    _write_submission(v7_path, test_qs, v7_cons)
    print(f"Wrote {v7_path}: {v7_stats}")

    raw_v8 = build_cross_arch_ensemble(test_qs, v5=v5, v4=v4, v2=v2, v1=v1)
    v8_cons, v8_stats = apply_canonical_cluster_consensus(test_qs, raw_v8)
    v8_path = Path("submission/v8_cross_arch_consensus_ensemble.csv")
    _write_submission(v8_path, test_qs, v8_cons)
    shutil.copyfile(v8_path, Path("submission.csv"))
    print(f"Wrote {v8_path} & submission.csv: {v8_stats}")


if __name__ == "__main__":
    main()
