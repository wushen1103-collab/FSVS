from __future__ import annotations

import pandas as pd
import numpy as np

from fsvs_lit_pcba.chemistry_analysis import (
    compute_top_hit_diversity,
    find_activity_cliff_compounds,
    support_conformal_confidence,
)
from fsvs_lit_pcba.bindingdb import prepare_bindingdb_binary_table


def test_prepare_bindingdb_binary_table_deduplicates_and_filters_targets() -> None:
    frame = pd.DataFrame(
        [
            {"ID1": 1, "X1": "c1ccccc1O", "ID2": "P1", "X2": "MSEQ1", "Y": 100.0},
            {"ID1": 2, "X1": "c1ccccc1O", "ID2": "P1", "X2": "MSEQ1", "Y": 200.0},
            {"ID1": 3, "X1": "CCO", "ID2": "P1", "X2": "MSEQ1", "Y": 20000.0},
            {"ID1": 4, "X1": "CCN", "ID2": "P1", "X2": "MSEQ1", "Y": 50000.0},
            {"ID1": 5, "X1": "CCC", "ID2": "P2", "X2": "MSEQ2", "Y": 50.0},
            {"ID1": 6, "X1": "CCCl", "ID2": "P2", "X2": "MSEQ2", "Y": 90.0},
        ]
    )

    clean = prepare_bindingdb_binary_table(
        frame=frame,
        active_threshold_nm=1000.0,
        inactive_threshold_nm=10000.0,
        min_pos=1,
        min_neg=2,
    )

    assert clean["target_id"].tolist() == ["P1", "P1", "P1"]
    assert clean["smiles"].tolist().count("Oc1ccccc1") == 1
    assert clean["label"].tolist() == [1, 0, 0]


def test_activity_cliff_detection_marks_high_similarity_large_affinity_gaps() -> None:
    smiles = ["c1ccccc1O", "c1ccccc1N", "CCCCCC"]
    affinities = np.asarray([10.0, 10000.0, 50.0], dtype=np.float64)

    flags = find_activity_cliff_compounds(
        smiles=smiles,
        affinities_nm=affinities,
        similarity_threshold=0.3,
        fold_threshold=100.0,
    )

    assert flags.tolist() == [True, True, False]


def test_top_hit_diversity_counts_unique_scaffolds_and_clusters() -> None:
    smiles = ["c1ccccc1O", "c1ccccc1N", "CCO", "CCN"]
    scores = np.asarray([0.9, 0.8, 0.7, 0.6], dtype=np.float64)

    summary = compute_top_hit_diversity(smiles=smiles, scores=scores, top_n=4, cluster_threshold=0.6)

    assert summary["top_n"] == 4
    assert summary["unique_smiles"] == 4
    assert summary["unique_scaffolds"] == 3
    assert summary["cluster_count_t0_6"] >= 2


def test_support_conformal_confidence_gives_higher_confidence_to_clear_hits() -> None:
    query_scores = np.asarray([3.0, 0.2, -2.5], dtype=np.float64)
    support_scores = np.asarray([2.1, 1.5, -1.0, -2.0], dtype=np.float64)
    support_labels = np.asarray([1, 1, 0, 0], dtype=np.int64)

    confidence = support_conformal_confidence(
        query_scores=query_scores,
        support_scores=support_scores,
        support_labels=support_labels,
    )

    assert confidence["predicted_label"].tolist() == [1, 1, 0]
    assert confidence["confidence"][0] > confidence["confidence"][1]
    assert confidence["confidence"][2] > confidence["confidence"][1]

