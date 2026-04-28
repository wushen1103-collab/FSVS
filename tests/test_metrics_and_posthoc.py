from __future__ import annotations

import numpy as np

from fsvs_lit_pcba.metrics import compute_classification_metrics
from fsvs_lit_pcba.posthoc import (
    brier_score,
    expected_calibration_error,
    support_similarity_features,
)


def test_classification_metrics_include_bedroc_and_normalized_early_enrichment() -> None:
    labels = np.asarray([1] * 5 + [0] * 95, dtype=np.int64)
    perfect_scores = np.linspace(1.0, 0.0, num=100, dtype=np.float64)
    worst_scores = perfect_scores[::-1].copy()

    perfect = compute_classification_metrics(labels, perfect_scores)
    worst = compute_classification_metrics(labels, worst_scores)

    assert "bedroc80_5" in perfect
    assert "ef0_5" in perfect
    assert "nef1" in perfect
    assert perfect["bedroc80_5"] > worst["bedroc80_5"]
    assert perfect["nef1"] > worst["nef1"]
    assert perfect["ef0_5"] > 0.0


def test_support_similarity_features_track_positive_and_negative_neighbors() -> None:
    support_fps = np.asarray(
        [
            [1, 1, 1, 0, 0, 0],  # positive
            [0, 0, 0, 1, 1, 1],  # negative
        ],
        dtype=np.uint8,
    )
    support_labels = np.asarray([1, 0], dtype=np.int64)
    query_fps = np.asarray(
        [
            [1, 1, 1, 0, 0, 0],  # positive-like
            [0, 0, 0, 1, 1, 1],  # negative-like
        ],
        dtype=np.uint8,
    )

    features = support_similarity_features(
        query_fps=query_fps,
        support_fps=support_fps,
        support_labels=support_labels,
    )

    assert features["max_sim_support_pos"].tolist() == [1.0, 0.0]
    assert features["max_sim_support_neg"].tolist() == [0.0, 1.0]
    assert features["max_sim_support_any"].tolist() == [1.0, 1.0]


def test_calibration_helpers_reward_better_probabilities() -> None:
    labels = np.asarray([1, 1, 0, 0], dtype=np.int64)
    good = np.asarray([0.95, 0.80, 0.10, 0.05], dtype=np.float64)
    bad = np.asarray([0.95, 0.85, 0.80, 0.70], dtype=np.float64)

    assert expected_calibration_error(labels, good, n_bins=2) < expected_calibration_error(labels, bad, n_bins=2)
    assert brier_score(labels, good) < brier_score(labels, bad)

