"""Unit tests for non-RAG baselines, tracker, and CLI entrypoint."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from mcq_rag.cli import _prediction_cache_key, app
from mcq_rag.config.settings import AppConfig
from mcq_rag.evaluation.baselines import (
    evaluate_majority_baseline,
    evaluate_tfidf_cosine_baseline,
    evaluate_tfidf_logreg_cv,
)
from mcq_rag.evaluation.tracker import ExperimentRecord, ExperimentTracker
from mcq_rag.schemas import MCQQuestion


def _make_baseline_questions() -> list[MCQQuestion]:
    qs: list[MCQQuestion] = []
    answers = ["A", "B", "C", "D", "E"]
    for i in range(15):
        ans = answers[i % 5]
        qs.append(
            MCQQuestion(
                question_id=str(i),
                canonical_id=f"C{i:03d}",
                prompt=f"Topic {i} scientific question about phenomenon_{i}?",
                options={
                    "A": f"phenomenon_{i} alpha description" if ans == "A" else f"distractor A {i}",
                    "B": f"phenomenon_{i} beta description" if ans == "B" else f"distractor B {i}",
                    "C": f"phenomenon_{i} gamma description" if ans == "C" else f"distractor C {i}",
                    "D": f"phenomenon_{i} delta description" if ans == "D" else f"distractor D {i}",
                    "E": f"phenomenon_{i} epsilon description" if ans == "E" else f"distractor E {i}",
                },
                answer=ans,  # type: ignore[arg-type]
            )
        )
    return qs


def test_baselines_and_experiment_tracker(tmp_path: Path) -> None:
    qs = _make_baseline_questions()
    _, maj_m = evaluate_majority_baseline(qs[:10], qs[10:])
    assert 0.0 <= maj_m["map3"] <= 1.0

    _, cos_m = evaluate_tfidf_cosine_baseline(qs)
    assert cos_m["map3"] > 0.5

    cv_m = evaluate_tfidf_logreg_cv(qs, n_splits=3, seed=42, grouped=True)
    assert cv_m["num_questions"] == 15.0

    tracker = ExperimentTracker(output_dir=tmp_path / "exp")
    rec = ExperimentRecord(
        experiment_id="unit_exp_1",
        dataset_version="test",
        split_name="val",
        num_questions=15,
        embedding_model="hashing",
        chunking_strategy="recursive_token",
        retrieval_method="hybrid",
        reranker_model="none",
        generation_model="mock",
        workflow_mode="single_pass",
        metrics={"map3": 0.75, "top1_accuracy": 0.6, "top3_accuracy": 0.9, "invalid_output_rate": 0.0, "mean_latency_ms": 12.3},
        execution_time_s=0.5,
    )
    tracker.log(rec)
    tracker.log(rec.model_copy(update={"metrics": {**rec.metrics, "map3": 0.90}}))
    report = tracker.write_markdown_report()
    assert report.exists()
    report_txt = report.read_text(encoding="utf-8")
    assert report_txt.count("`unit_exp_1`") == 1
    assert "0.9000" in report_txt


def test_cli_help_succeeds() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "audit-data" in res.stdout
    assert "build-index" in res.stdout


def test_prediction_cache_key_tracks_pipeline_parameters() -> None:
    q = _make_baseline_questions()[0]
    cfg_base = AppConfig()
    cfg_rerank = AppConfig()
    cfg_rerank.reranking.rerank_query_mode = "clean_prompt"
    cfg_parent = AppConfig()
    cfg_parent.reranking.use_parent_text = True
    cfg_think = AppConfig()
    cfg_think.generation.thinking_budget = 512

    keys = {
        _prediction_cache_key(q, cfg_base),
        _prediction_cache_key(q, cfg_rerank),
        _prediction_cache_key(q, cfg_parent),
        _prediction_cache_key(q, cfg_think),
    }
    assert len(keys) == 4
