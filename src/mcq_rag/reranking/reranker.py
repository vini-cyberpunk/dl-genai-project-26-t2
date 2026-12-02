"""CrossEncoder reranking, deterministic fallback reranker, and multi-chunk context assembly."""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

import numpy as np

from mcq_rag.config.settings import RerankingConfig
from mcq_rag.schemas import RetrievedChunk
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import tokenize_lexical

logger = get_logger(__name__)


class BaseReranker(Protocol):
    """Protocol for chunk rerankers."""

    model_name: str

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Re-score and sort candidate chunks in descending relevance."""


class NoOpReranker:
    """Pass-through reranker used for no-rerank ablation comparisons."""

    model_name = "none"

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return [c.model_copy(update={"rank": idx}) for idx, c in enumerate(candidates, start=1)]


class LexicalOverlapReranker:
    """Fast deterministic reranker for offline tests without CrossEncoder weights."""

    model_name = "lexical-overlap"

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        q_tokens = set(tokenize_lexical(query))
        scored: list[tuple[float, RetrievedChunk]] = []
        for cand in candidates:
            c_tokens = set(tokenize_lexical(f"{cand.chunk.title} {cand.chunk.text}"))
            overlap = (len(q_tokens & c_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
            combined = float(overlap * 5.0 + cand.score)
            scored.append((combined, cand))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            cand.model_copy(update={"rerank_score": sc, "score": sc, "rank": idx})
            for idx, (sc, cand) in enumerate(scored, start=1)
        ]


class CrossEncoderReranker:
    """Neural CrossEncoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device)
        logger.info("Loaded CrossEncoder reranker: %s", model_name)

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        pairs = [(query, f"{c.chunk.title}: {c.chunk.text}") for c in candidates]
        raw_scores = np.asarray(self.model.predict(pairs, show_progress_bar=False), dtype=np.float64)
        order = np.argsort(-raw_scores, kind="stable").tolist()
        reranked: list[RetrievedChunk] = []
        for rank, idx in enumerate(order, start=1):
            sc = float(raw_scores[idx])
            reranked.append(
                candidates[idx].model_copy(
                    update={"rerank_score": sc, "score": sc, "rank": rank}
                )
            )
        return reranked


def build_reranker(config: RerankingConfig, offline_fallback: bool = False) -> BaseReranker:
    """Instantiate configured reranker backend."""
    if not config.enabled:
        return NoOpReranker()
    if offline_fallback:
        return LexicalOverlapReranker()
    return CrossEncoderReranker(model_name=config.model_name)


class ContextAssembler:
    """Selects diverse, deduplicated multi-chunk evidence within word/token budgets."""

    def __init__(self, config: RerankingConfig) -> None:
        self.config = config

    def assemble(
        self,
        ranked_chunks: list[RetrievedChunk],
    ) -> tuple[str, list[RetrievedChunk], dict[str, RetrievedChunk]]:
        """Assemble top-N diverse chunks into citation-tagged context text.

        Returns:
            formatted_context: Citation-tagged context block `[C1] ...`
            selected_chunks: Ordered list of selected RetrievedChunk items
            citation_map: Mapping from citation tag (`C1`) and chunk_id to RetrievedChunk
        """
        if not ranked_chunks:
            return "No relevant context retrieved.", [], {}

        selected: list[RetrievedChunk] = []
        doc_counts: dict[str, int] = defaultdict(int)
        seen_token_sets: list[set[str]] = []
        seen_parent_ids: set[str] = set()
        total_words = 0

        for cand in ranked_chunks:
            if len(selected) >= self.config.top_n_context:
                break
            if (
                selected
                and cand.rerank_score is not None
                and cand.rerank_score < self.config.min_rerank_score
            ):
                continue
            if doc_counts[cand.chunk.doc_id] >= self.config.max_chunks_per_doc:
                continue

            use_parent = (
                self.config.use_parent_text
                and cand.chunk.parent_text is not None
                and cand.chunk.parent_id is not None
            )
            if use_parent:
                assert cand.chunk.parent_id is not None
                if cand.chunk.parent_id in seen_parent_ids:
                    continue
                passage_text = cand.chunk.parent_text or cand.chunk.text
            else:
                passage_text = cand.chunk.text

            toks = set(tokenize_lexical(passage_text))
            is_near_dup = any(
                (len(toks & prev) / max(1, len(toks | prev))) >= 0.85 for prev in seen_token_sets
            )
            if is_near_dup:
                continue

            words_in_passage = len(passage_text.split())
            if selected and (total_words + words_in_passage > self.config.max_context_words):
                continue

            selected.append(cand)
            doc_counts[cand.chunk.doc_id] += 1
            seen_token_sets.append(toks)
            if use_parent and cand.chunk.parent_id is not None:
                seen_parent_ids.add(cand.chunk.parent_id)
            total_words += words_in_passage

        # Ensure at least the top candidate is included even if longer than max_context_words
        if not selected:
            selected.append(ranked_chunks[0])

        lines: list[str] = []
        citation_map: dict[str, RetrievedChunk] = {}
        for idx, item in enumerate(selected, start=1):
            cite_tag = f"C{idx}"
            text_body = (
                item.chunk.parent_text
                if (self.config.use_parent_text and item.chunk.parent_text)
                else item.chunk.text
            )
            lines.append(f"[{cite_tag}] (Source: {item.chunk.title} | ID: {item.chunk.chunk_id})\n{text_body}")
            citation_map[cite_tag] = item
            citation_map[item.chunk.chunk_id] = item

        return "\n\n".join(lines), selected, citation_map
