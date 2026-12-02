"""Unsupervised canonical paraphrase consensus across equivalent MCQ variants."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher

from mcq_rag.ingestion.dataset import assign_canonical_clusters
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion, OptionLetter


def _align_option_letters(
    source_q: MCQQuestion,
    reference_q: MCQQuestion,
    min_ratio: float = 0.70,
) -> dict[OptionLetter, OptionLetter]:
    """Map source question's option letters A..E onto reference question's option letters by meaning."""
    mapping: dict[OptionLetter, OptionLetter] = {}
    used_refs: set[OptionLetter] = set()
    # Exact match pass first
    for src_opt in OPTION_LETTERS:
        src_txt = source_q.options[src_opt].strip().lower()
        for ref_opt in OPTION_LETTERS:
            if ref_opt not in used_refs and src_txt == reference_q.options[ref_opt].strip().lower():
                mapping[src_opt] = ref_opt
                used_refs.add(ref_opt)
                break
    # Fuzzy semantic match pass for synonym-perturbed options
    remaining_src = [o for o in OPTION_LETTERS if o not in mapping]
    for src_opt in remaining_src:
        src_txt = source_q.options[src_opt].strip().lower()
        best_ref: OptionLetter | None = None
        best_score = -1.0
        for ref_opt in OPTION_LETTERS:
            if ref_opt in used_refs:
                continue
            score = SequenceMatcher(None, src_txt, reference_q.options[ref_opt].strip().lower()).ratio()
            if score > best_score:
                best_score = score
                best_ref = ref_opt
        if best_ref is not None and best_score >= min_ratio:
            mapping[src_opt] = best_ref
            used_refs.add(best_ref)
        else:
            fallback = src_opt if src_opt not in used_refs else next(o for o in OPTION_LETTERS if o not in used_refs)
            mapping[src_opt] = fallback
            used_refs.add(fallback)
    return mapping


def apply_canonical_cluster_consensus(
    questions: list[MCQQuestion],
    top3_by_qid: dict[str, str],
) -> tuple[dict[str, str], dict[str, int]]:
    """Aggregate RRF rankings across paraphrase realizations inside each canonical cluster.

    Uses zero ground-truth labels: assigns clusters via unsupervised token similarity over
    the batch itself, deduplicates identical `(clean_prompt, options)` repeats so one wording
    never dominates by frequency alone, aligns options by semantic similarity, and breaks exact
    Top-1 ties in favor of each variant's own original prediction.
    """
    if not questions:
        return dict(top3_by_qid), {"clusters": 0, "rows_updated": 0}

    clustered, _ = assign_canonical_clusters([q.model_copy(deep=True) for q in questions])
    by_cluster: dict[str, list[MCQQuestion]] = defaultdict(list)
    for q in clustered:
        by_cluster[q.canonical_id or q.question_id].append(q)

    updated = dict(top3_by_qid)
    rows_updated = 0
    valid_set = set(OPTION_LETTERS)

    def _valid_tokens(raw: str) -> list[OptionLetter]:
        out: list[OptionLetter] = []
        for tok in raw.split():
            if tok in valid_set:
                out.append(tok)
        return out

    for members in by_cluster.values():
        if len(members) < 2:
            continue
        # Deduplicate identical query realizations so duplicates don't inflate one paraphrase's vote
        unique_realizations: dict[tuple[str, tuple[str, ...]], MCQQuestion] = {}
        for m in members:
            sig = (
                (m.clean_prompt or m.prompt).strip().lower(),
                tuple(m.options[o].strip().lower() for o in OPTION_LETTERS),
            )
            if sig not in unique_realizations:
                unique_realizations[sig] = m

        distinct = list(unique_realizations.values())
        if len(distinct) < 2:
            continue

        ref_q = distinct[0]
        ref_top1_counts: dict[OptionLetter, int] = defaultdict(int)
        ref_rrf_scores: dict[OptionLetter, float] = {o: 0.0 for o in OPTION_LETTERS}

        for member in distinct:
            pred_str = top3_by_qid.get(member.question_id, "")
            toks = _valid_tokens(pred_str)
            if not toks:
                continue
            fwd_map = _align_option_letters(member, ref_q)
            ref_top1_counts[fwd_map[toks[0]]] += 1
            for rank, opt in enumerate(toks):
                ref_opt = fwd_map[opt]
                ref_rrf_scores[ref_opt] += 1.0 / (rank + 1.0)

        if not ref_top1_counts:
            continue

        max_votes = max(ref_top1_counts.values())
        top_winners = [o for o, c in ref_top1_counts.items() if c == max_votes]

        for member in members:
            pred_str = top3_by_qid.get(member.question_id, "")
            orig_toks = _valid_tokens(pred_str)
            if len(orig_toks) < 3:
                continue
            fwd_map = _align_option_letters(member, ref_q)
            rev_map: dict[OptionLetter, OptionLetter] = {v: k for k, v in fwd_map.items()}
            # Check whether cluster majority unambiguously overrides this variant's Top-1
            local_scores: dict[OptionLetter, float] = {
                opt: ref_rrf_scores[fwd_map[opt]] for opt in OPTION_LETTERS
            }
            if len(top_winners) == 1:
                winner_member = rev_map[top_winners[0]]
                # Boost clear Top-1 winner above any lower-vote candidates while preserving RRF on ranks 2-3
                local_scores[winner_member] += 10.0
            else:
                # On exact vote ties, preserve this variant's own Top-1 prediction
                local_scores[orig_toks[0]] += 10.0

            ranked = sorted(
                OPTION_LETTERS,
                key=lambda o: (
                    -local_scores[o],
                    orig_toks.index(o) if o in orig_toks else 99,
                    o,
                ),
            )[:3]
            new_str = " ".join(ranked)
            if new_str != pred_str:
                updated[member.question_id] = new_str
                rows_updated += 1

    return updated, {"clusters": len(by_cluster), "rows_updated": rows_updated}
