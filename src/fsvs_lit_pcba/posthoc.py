from __future__ import annotations

import math

import numpy as np

from .baselines import tanimoto_similarity_matrix


def support_similarity_features(
    query_fps: np.ndarray,
    support_fps: np.ndarray,
    support_labels: np.ndarray,
) -> dict[str, np.ndarray]:
    similarities = tanimoto_similarity_matrix(query_fps=query_fps, support_fps=support_fps)
    support_labels = np.asarray(support_labels, dtype=np.int64)
    pos_mask = support_labels == 1
    neg_mask = support_labels == 0
    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        raise ValueError("support set must include both positive and negative examples")
    return {
        "max_sim_support_any": similarities.max(axis=1).astype(np.float32),
        "max_sim_support_pos": similarities[:, pos_mask].max(axis=1).astype(np.float32),
        "max_sim_support_neg": similarities[:, neg_mask].max(axis=1).astype(np.float32),
    }


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def brier_score(labels: np.ndarray, probabilities: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return float(np.mean((probabilities - labels) ** 2))


def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(labels) == 0:
        return float("nan")
    bin_edges = np.linspace(0.0, 1.0, num=n_bins + 1, dtype=np.float64)
    total = float(len(labels))
    ece = 0.0
    for idx in range(n_bins):
        lo = bin_edges[idx]
        hi = bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (probabilities >= lo) & (probabilities <= hi)
        else:
            mask = (probabilities >= lo) & (probabilities < hi)
        if not mask.any():
            continue
        bin_conf = float(probabilities[mask].mean())
        bin_acc = float(labels[mask].mean())
        ece += (mask.sum() / total) * math.fabs(bin_acc - bin_conf)
    return float(ece)

