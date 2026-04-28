from __future__ import annotations

import numpy as np
import pytest

from fsvs_lit_pcba.hybrid import compute_hybrid_scores, parse_candidate_weights
from fsvs_lit_pcba.splitters import (
    build_support_scaffold_disjoint_query_mask,
    select_scaffold_heldout_support_indices,
)


def test_hybrid_uses_proto_signal_when_support_prefers_it() -> None:
    adapted_scores = np.asarray([0.2, 0.1, -0.1, -0.2, 0.0, 0.0], dtype=np.float32)
    proto_scores = np.asarray([2.0, 1.0, -1.0, -2.0, 1.5, -1.5], dtype=np.float32)
    support_idx = np.asarray([0, 1, 2, 3], dtype=np.int64)
    support_labels = np.asarray([1, 1, 0, 0], dtype=np.int64)

    hybrid_scores, details = compute_hybrid_scores(
        adapted_scores=adapted_scores,
        proto_scores=proto_scores,
        support_idx=support_idx,
        support_labels=support_labels,
        candidate_weights=(0.0, 0.5, 1.0, 2.0, 4.0),
    )

    assert details["selected_weight"] > 0.0
    assert hybrid_scores[4] > hybrid_scores[5]


def test_hybrid_selection_can_optimize_average_precision() -> None:
    adapted_scores = np.asarray([2.0, 0.2, 1.8, -0.5, 0.3, 0.1], dtype=np.float32)
    proto_scores = np.asarray([0.0, 1.0, -0.4, 0.0, 0.4, -0.4], dtype=np.float32)
    support_idx = np.asarray([0, 1, 2, 3], dtype=np.int64)
    support_labels = np.asarray([1, 1, 0, 0], dtype=np.int64)

    _, details = compute_hybrid_scores(
        adapted_scores=adapted_scores,
        proto_scores=proto_scores,
        support_idx=support_idx,
        support_labels=support_labels,
        candidate_weights=(0.0, 0.5, 2.0),
        selection_objective="average_precision",
    )

    assert details["selection_objective"] == "average_precision"
    assert details["selected_weight"] == 2.0
    assert len(details["selection_trace"]) == 3


def test_parse_candidate_weights_accepts_csv_grid() -> None:
    assert parse_candidate_weights("0, 0.5, 1, 4, 8") == (0.0, 0.5, 1.0, 4.0, 8.0)


def test_parse_candidate_weights_rejects_negative_values() -> None:
    with pytest.raises(ValueError):
        parse_candidate_weights("0, 1, -2")


def test_hybrid_selection_rejects_unknown_objective() -> None:
    adapted_scores = np.asarray([0.2, 0.1, -0.1, -0.2], dtype=np.float32)
    proto_scores = np.asarray([2.0, 1.0, -1.0, -2.0], dtype=np.float32)
    support_idx = np.asarray([0, 1, 2, 3], dtype=np.int64)
    support_labels = np.asarray([1, 1, 0, 0], dtype=np.int64)

    with pytest.raises(ValueError):
        compute_hybrid_scores(
            adapted_scores=adapted_scores,
            proto_scores=proto_scores,
            support_idx=support_idx,
            support_labels=support_labels,
            selection_objective="not_real",
        )


def test_scaffold_heldout_support_selection_leaves_query_on_unseen_scaffolds() -> None:
    smiles = np.asarray(
        [
            "c1ccccc1O",   # pos scaffold A
            "c1ccccc1N",   # pos scaffold A
            "c1ccncc1O",   # pos scaffold B
            "c1ccncc1N",   # pos scaffold B
            "C1CCCCC1",    # neg scaffold C
            "C1CCCCC1O",   # neg scaffold C
            "C1CCCCN1",    # neg scaffold D
            "C1CCCCN1O",   # neg scaffold D
        ],
        dtype=object,
    )
    labels = np.asarray([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)

    support_idx = select_scaffold_heldout_support_indices(
        labels=labels,
        smiles=smiles,
        k=2,
        seed=42,
    )
    query_mask = build_support_scaffold_disjoint_query_mask(
        smiles=smiles,
        support_idx=support_idx,
    )

    assert len(support_idx) == 4
    assert query_mask.sum() > 0
    # selected support comes from one positive scaffold and one negative scaffold,
    # leaving the alternate scaffolds available for query.
    assert query_mask.tolist().count(True) == 4

