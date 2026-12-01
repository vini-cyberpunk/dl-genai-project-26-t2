"""Unit tests for reranking, context assembly, strict parsing, providers, and metrics."""

from __future__ import annotations

import httpx
import pytest

from mcq_rag.config.settings import EnvSettings, GenerationConfig, RerankingConfig
from mcq_rag.evaluation.metrics import (
    compute_mcq_metrics,
    compute_retrieval_metrics,
    score_single_map3,
)
from mcq_rag.evaluation.rag_eval import evaluate_rag_groundedness
from mcq_rag.generation.parser import format_top3, parse_mcq_output, validate_citations
from mcq_rag.generation.providers import GeminiProvider, GroqProvider, OpenAICompatibleProvider
from mcq_rag.reranking.reranker import ContextAssembler
from mcq_rag.schemas import Chunk, MCQPrediction, MCQQuestion, RetrievedChunk


def test_context_assembler_dedup_diversity_and_budget() -> None:
    c1 = Chunk(chunk_id="d1_c0", doc_id="d1", title="Doc 1", chunk_index=0, text="Alpha beta gamma delta epsilon.", word_count=5)
    c1_dup = Chunk(chunk_id="d1_c1", doc_id="d1", title="Doc 1", chunk_index=1, text="Alpha beta gamma delta epsilon.", word_count=5)
    c1_other = Chunk(chunk_id="d1_c2", doc_id="d1", title="Doc 1", chunk_index=2, text="Distinct second passage in doc one.", word_count=6)
    c2 = Chunk(chunk_id="d2_c0", doc_id="d2", title="Doc 2", chunk_index=0, text="Completely unrelated astronomy topic passage.", word_count=5)

    ranked = [
        RetrievedChunk(chunk=c1, score=5.0, rank=1, retriever_name="test"),
        RetrievedChunk(chunk=c1_dup, score=4.9, rank=2, retriever_name="test"),
        RetrievedChunk(chunk=c1_other, score=4.5, rank=3, retriever_name="test"),
        RetrievedChunk(chunk=c2, score=4.0, rank=4, retriever_name="test"),
    ]
    assembler = ContextAssembler(RerankingConfig(top_n_context=3, max_chunks_per_doc=2, max_context_words=50))
    ctx, selected, cite_map = assembler.assemble(ranked)
    selected_ids = [s.chunk.chunk_id for s in selected]
    assert selected_ids == ["d1_c0", "d1_c2", "d2_c0"]
    assert "[C1]" in ctx and "[C3]" in ctx
    assert "C1" in cite_map and "d1_c0" in cite_map


def test_strict_parser_never_mines_english_words_or_invents_abc() -> None:
    # Prose with A,B,C,D,E letters inside words MUST NOT become ranked options!
    prose = "Based on the evidence, I cannot determine a reliable answer."
    parsed_prose = parse_mcq_output(prose)
    assert not parsed_prose.is_valid
    assert parsed_prose.ranked_options == []
    assert format_top3(parsed_prose.ranked_options, backfill_for_submission=False) == ""

    empty = parse_mcq_output("")
    assert not empty.is_valid
    assert format_top3(empty.ranked_options, backfill_for_submission=True) == "A B C"

    valid_json = parse_mcq_output(
        '```json\n{"ranked_options": ["C", "A", "C", "B"], "evidence_sufficient": true, '
        '"cited_chunk_ids": ["C1", "C9"], "rationale": "Dust causes reddening."}\n```'
    )
    assert valid_json.is_valid
    assert valid_json.parse_method == "json"
    assert valid_json.ranked_options == ["C", "A", "B"]

    valid_cites, cite_rate = validate_citations(valid_json.cited_chunk_ids, {"C1", "C2"})
    assert valid_cites == ["C1"]
    assert cite_rate == 0.5

    fallback = parse_mcq_output("Answer: D B E")
    assert fallback.is_valid
    assert fallback.parse_method == "strict_fallback"
    assert fallback.ranked_options == ["D", "B", "E"]


def test_providers_validate_credentials_and_retry() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiProvider(GenerationConfig(provider="gemini"), EnvSettings(GEMINI_API_KEY=None, GOOGLE_API_KEY=None))

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqProvider(GenerationConfig(provider="groq"), EnvSettings(GROQ_API_KEY=None))

    gemini_attempts = {"n": 0}

    def gemini_handler(req: httpx.Request) -> httpx.Response:
        gemini_attempts["n"] += 1
        assert req.headers.get("x-goog-api-key") == "test-gemini-key"
        if gemini_attempts["n"] == 1:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ranked_options": ["C", "A", "B"]}'}]}}],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 9, "totalTokenCount": 24},
            },
        )

    gemini_provider = GeminiProvider(
        config=GenerationConfig(provider="gemini", model_name="gemini-2.5-flash", max_retries=2),
        env=EnvSettings(GEMINI_API_KEY="test-gemini-key"),
        transport=httpx.MockTransport(gemini_handler),
    )
    g_resp = gemini_provider.generate([
        {"role": "system", "content": "Answer JSON."},
        {"role": "user", "content": "Question"},
    ])
    assert gemini_attempts["n"] == 2
    assert g_resp.total_tokens == 24
    assert '"C"' in g_resp.content

    attempts = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ranked_options": ["B", "A", "C"]}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
        )

    provider = OpenAICompatibleProvider(
        config=GenerationConfig(provider="openai_compatible", model_name="local-qwen", max_retries=2),
        env=EnvSettings(),
        transport=httpx.MockTransport(handler),
    )
    resp = provider.generate([{"role": "user", "content": "hi"}])
    assert attempts["n"] == 2
    assert resp.total_tokens == 20
    assert '"B"' in resp.content


def test_metrics_and_groundedness_calculations() -> None:
    assert score_single_map3("B", ["A", "B", "C"]) == pytest.approx(0.5)
    assert score_single_map3("B", ["B", "B", "B"]) == pytest.approx(1.0)
    assert score_single_map3("E", ["A", "B", "C"]) == pytest.approx(0.0)

    qs = [
        MCQQuestion(question_id="1", prompt="What is reddening?", options={k: f"opt {k}" for k in "ABCDE"}, answer="C"),
        MCQQuestion(question_id="2", prompt="What is fusion?", options={k: f"opt {k}" for k in "ABCDE"}, answer="A"),
    ]
    preds = [
        MCQPrediction(
            question_id="1",
            ranked_options=["B", "C", "A"],
            formatted_top3="B C A",
            is_valid_output=True,
            cited_chunk_ids=["C1"],
            valid_citations=["C1"],
            citation_validity=1.0,
            latency_ms=10.0,
        ),
        MCQPrediction(
            question_id="2",
            ranked_options=[],
            formatted_top3="",
            is_valid_output=False,
            parse_method="invalid",
            latency_ms=20.0,
        ),
    ]
    metrics = compute_mcq_metrics(qs, preds)
    assert metrics["map3"] == pytest.approx(0.25)
    assert metrics["invalid_output_rate"] == pytest.approx(0.5)
    assert metrics["mean_citation_validity"] == pytest.approx(1.0)

    ret = compute_retrieval_metrics(
        qrels={"1": {"d1", "d2"}},
        retrieved_ids={"1": ["d1", "d1", "d3", "d2"]},  # duplicate d1 must deduplicate
        ks=[1, 3],
    )
    assert ret["recall@1"] == pytest.approx(0.5)
    assert ret["recall@3"] == pytest.approx(1.0)
    assert ret["precision@3"] == pytest.approx(2.0 / 3.0, rel=1e-3)
    assert ret["mrr"] == pytest.approx(1.0)

    rag_eval = evaluate_rag_groundedness(qs, preds)
    assert "faithfulness_lexical_support" in rag_eval
