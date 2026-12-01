"""Unit tests for FAISS, BM25, Hybrid RRF retrieval, and manifest validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.fixtures.sample_corpus import make_sample_documents

from mcq_rag.chunking.chunkers import SentenceWindowChunker
from mcq_rag.config.settings import AppConfig, EmbeddingConfig
from mcq_rag.embeddings.embedder import HashingEmbedder
from mcq_rag.retrieval.bm25 import BM25Retriever
from mcq_rag.retrieval.dense import FAISSRetriever
from mcq_rag.retrieval.hybrid import reciprocal_rank_fusion
from mcq_rag.retrieval.index_store import IndexStore


def test_faiss_handles_small_corpus_empty_index_and_invalid_top_k() -> None:
    embedder = HashingEmbedder(dimension=64)
    retriever = FAISSRetriever(embedder)

    # Empty index returns [] rather than crashing
    assert retriever.retrieve("anything", top_k=5) == []

    with pytest.raises(ValueError):
        retriever.retrieve("anything", top_k=0)

    docs = make_sample_documents()[:2]
    chunks = SentenceWindowChunker(sentences_per_chunk=3, sentence_overlap=0).chunk_documents(docs)
    embs = embedder.encode_passages([c.text for c in chunks])
    retriever.build(chunks, embs)

    # Requesting top_k > ntotal must clamp cleanly without -1 negative indexing
    hits = retriever.retrieve("Heidegger time", top_k=100)
    assert len(hits) == len(chunks)
    assert all(h.rank == idx for idx, h in enumerate(hits, start=1))

    # Rebuilding resets instead of duplicating vectors
    retriever.build(chunks, embs)
    assert retriever.index.ntotal == len(chunks)


def test_bm25_exact_acronym_matching_and_positive_filter() -> None:
    docs = make_sample_documents()
    chunks = SentenceWindowChunker().chunk_documents(docs)
    bm25 = BM25Retriever()
    bm25.build(chunks)

    hits = bm25.retrieve("CEERS-93316 redshift", top_k=5)
    assert len(hits) >= 1
    assert hits[0].chunk.title == "CEERS-93316"
    assert all(h.score > 0.0 for h in hits)
    assert bm25.retrieve("zzzzunseenword1234", top_k=5) == []


def test_rrf_fuses_dense_and_bm25_and_manifest_validates(tmp_path: Path) -> None:
    docs = make_sample_documents()
    cfg = AppConfig(
        embedding=EmbeddingConfig(backend="hashing", hashing_dim=64),
    )
    cfg.data.knowledge_base_dir = tmp_path / "kb"
    embedder = HashingEmbedder(dimension=64)

    bundle = IndexStore.build_and_save(docs, embedder=embedder, config=cfg)
    assert bundle.manifest.num_documents == 4

    dense_hits = bundle.dense.retrieve("Heidegger time existence", top_k=4)
    bm25_hits = bundle.bm25.retrieve("Heidegger time existence", top_k=4)
    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=3)
    assert len(fused) <= 3
    assert fused[0].chunk.title == "Martin Heidegger"

    # Reload with matching config succeeds
    reloaded = IndexStore.load(embedder=embedder, config=cfg)
    assert reloaded.manifest.corpus_sha256 == bundle.manifest.corpus_sha256

    # Mismatched embedder fails loudly instead of silently returning corrupt results
    wrong_embedder = HashingEmbedder(dimension=128)
    with pytest.raises(ValueError, match="embedding_model mismatch"):
        IndexStore.load(embedder=wrong_embedder, config=cfg)
