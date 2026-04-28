from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

DEFAULT_HYBRID_CANDIDATE_WEIGHTS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
HYBRID_SELECTION_OBJECTIVES: tuple[str, ...] = ("bce", "average_precision", "auroc")


def parse_candidate_weights(text: str) -> tuple[float, ...]:
    parts = [part.strip() for part in text.split(",")]
    values = tuple(float(part) for part in parts if part)
    if not values:
        raise ValueError("hybrid weight grid must contain at least one value")
    if any(value < 0.0 for value in values):
        raise ValueError("hybrid weight grid must be nonnegative")
    return values


def zscore_from_support(
    scores: np.ndarray,
    support_idx: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, float]]:
    scores = np.asarray(scores, dtype=np.float32)
    support_idx = np.asarray(support_idx, dtype=np.int64)
    mean = float(scores[support_idx].mean())
    std = float(scores[support_idx].std())
    if std < eps:
        std = 1.0
    normalized = (scores - mean) / std
    return normalized.astype(np.float32), {"mean": mean, "std": std}


def select_hybrid_weight(
    adapted_support: np.ndarray,
    proto_support: np.ndarray,
    labels_support: np.ndarray,
    candidate_weights: tuple[float, ...] = DEFAULT_HYBRID_CANDIDATE_WEIGHTS,
    selection_objective: str = "bce",
) -> tuple[float, list[dict[str, float]], float, bool]:
    labels_np = np.asarray(labels_support, dtype=np.int64)
    labels_t = torch.as_tensor(labels_np, dtype=torch.float32)
    higher_is_better = selection_objective != "bce"
    best_weight = float(candidate_weights[0])
    best_value = float("-inf") if higher_is_better else float("inf")
    selection_trace: list[dict[str, float]] = []
    for weight in candidate_weights:
        logits = torch.as_tensor(adapted_support + weight * proto_support, dtype=torch.float32)
        if selection_objective == "bce":
            value = float(nn.BCEWithLogitsLoss()(logits, labels_t).detach().cpu())
            is_better = value < best_value - 1e-8
        elif selection_objective == "average_precision":
            value = float(average_precision_score(labels_np, logits.detach().cpu().numpy()))
            is_better = value > best_value + 1e-8
        elif selection_objective == "auroc":
            value = float(roc_auc_score(labels_np, logits.detach().cpu().numpy()))
            is_better = value > best_value + 1e-8
        else:
            raise ValueError(f"unknown hybrid selection objective: {selection_objective}")
        selection_trace.append({"weight": float(weight), "objective_value": value})
        if is_better:
            best_value = value
            best_weight = float(weight)
    return best_weight, selection_trace, best_value, higher_is_better


def compute_hybrid_scores(
    adapted_scores: np.ndarray,
    proto_scores: np.ndarray,
    support_idx: np.ndarray,
    support_labels: np.ndarray,
    candidate_weights: tuple[float, ...] = DEFAULT_HYBRID_CANDIDATE_WEIGHTS,
    selection_objective: str = "bce",
) -> tuple[np.ndarray, dict[str, object]]:
    adapted_z, adapted_stats = zscore_from_support(adapted_scores, support_idx)
    proto_z, proto_stats = zscore_from_support(proto_scores, support_idx)
    selected_weight, selection_trace, best_value, higher_is_better = select_hybrid_weight(
        adapted_support=adapted_z[support_idx],
        proto_support=proto_z[support_idx],
        labels_support=np.asarray(support_labels, dtype=np.int64),
        candidate_weights=candidate_weights,
        selection_objective=selection_objective,
    )
    hybrid_scores = adapted_z + selected_weight * proto_z
    return hybrid_scores.astype(np.float32), {
        "selected_weight": selected_weight,
        "candidate_weights": list(candidate_weights),
        "selection_objective": selection_objective,
        "selection_higher_is_better": higher_is_better,
        "selected_weight_objective_value": best_value,
        "selection_trace": selection_trace,
        "adapted_support_stats": adapted_stats,
        "proto_support_stats": proto_stats,
    }

