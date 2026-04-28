from __future__ import annotations

from pathlib import Path

import numpy as np

from fsvs_lit_pcba.baselines import (
    support_knn_scores,
    support_tanimoto_prototype_scores,
)
from fsvs_lit_pcba.data import TargetRecord, target_matches_holdout
from fsvs_lit_pcba.novelty import build_query_novelty_mask


def test_exact_and_scaffold_query_filters_remove_seen_chemotypes() -> None:
    smiles = np.asarray(
        [
            "c1ccccc1O",    # exact duplicate of training active
            "c1ccccc1N",    # same benzene scaffold as training active
            "c1ccncc1O",    # novel exact and novel scaffold
        ],
        dtype=object,
    )
    reference_exact = {"c1ccccc1O"}
    reference_scaffolds = {"c1ccccc1"}

    exact_mask = build_query_novelty_mask(
        smiles=smiles,
        mode="purified_exact",
        reference_exact_smiles=reference_exact,
        reference_scaffolds=set(),
    )
    scaffold_mask = build_query_novelty_mask(
        smiles=smiles,
        mode="scaffold_novel",
        reference_exact_smiles=set(),
        reference_scaffolds=reference_scaffolds,
    )

    assert exact_mask.tolist() == [False, True, True]
    assert scaffold_mask.tolist() == [False, False, True]


def test_support_only_similarity_baselines_rank_positive_like_query_higher() -> None:
    support_fps = np.asarray(
        [
            [1, 1, 1, 0, 0, 0],  # positive
            [1, 1, 0, 0, 0, 0],  # positive
            [0, 0, 0, 1, 1, 1],  # negative
            [0, 0, 0, 1, 1, 0],  # negative
        ],
        dtype=np.uint8,
    )
    support_labels = np.asarray([1, 1, 0, 0], dtype=np.int64)
    query_fps = np.asarray(
        [
            [1, 1, 1, 0, 0, 0],  # positive-like
            [0, 0, 0, 1, 1, 1],  # negative-like
        ],
        dtype=np.uint8,
    )

    proto_scores = support_tanimoto_prototype_scores(
        support_fps=support_fps,
        support_labels=support_labels,
        query_fps=query_fps,
    )
    knn_scores = support_knn_scores(
        support_fps=support_fps,
        support_labels=support_labels,
        query_fps=query_fps,
        n_neighbors=3,
    )

    assert proto_scores[0] > proto_scores[1]
    assert knn_scores[0] > knn_scores[1]


def test_target_matches_holdout_respects_requested_identity_mode() -> None:
    holdout = TargetRecord(
        target_id="ESR1_ant",
        target_group="nuclear_receptor",
        protein_sequence="MSEQ",
        target_dir=Path("/tmp/esr1_ant"),
        uniprot_id="P03372",
        source_target_id="ESR1_ANTAGONIST",
    )
    same_uniprot = TargetRecord(
        target_id="ESR1_ago",
        target_group="nuclear_receptor",
        protein_sequence="MSEQ",
        target_dir=Path("/tmp/esr1_ago"),
        uniprot_id="P03372",
        source_target_id="ESR1_AGONIST",
    )
    different = TargetRecord(
        target_id="PPARG",
        target_group="nuclear_receptor",
        protein_sequence="OTHERSEQ",
        target_dir=Path("/tmp/pparg"),
        uniprot_id="P37231",
        source_target_id="PPARG",
    )

    assert not target_matches_holdout(same_uniprot, holdout, mode="target_id")
    assert target_matches_holdout(same_uniprot, holdout, mode="uniprot_id")
    assert target_matches_holdout(same_uniprot, holdout, mode="protein_sequence")
    assert not target_matches_holdout(different, holdout, mode="uniprot_id")

