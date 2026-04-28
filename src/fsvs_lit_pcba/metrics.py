from __future__ import annotations

import math

import numpy as np
from rdkit.ML.Scoring.Scoring import CalcBEDROC
from sklearn.metrics import average_precision_score, roc_auc_score


def enrichment_factor(labels: np.ndarray, scores: np.ndarray, fraction: float = 0.01) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_total = len(labels)
    n_pos = int(labels.sum())
    if n_total == 0 or n_pos == 0:
        return float("nan")
    top_k = max(1, int(math.ceil(n_total * fraction)))
    ranking = np.argsort(-scores)[:top_k]
    hits_top = int(labels[ranking].sum())
    expected_hits = n_pos * (top_k / n_total)
    return float(hits_top / expected_hits) if expected_hits > 0 else float("nan")


def topk_hit_rate(labels: np.ndarray, scores: np.ndarray, fraction: float = 0.01) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    top_k = max(1, int(math.ceil(len(labels) * fraction)))
    ranking = np.argsort(-scores)[:top_k]
    return float(labels[ranking].mean())


def normalized_enrichment_factor(labels: np.ndarray, scores: np.ndarray, fraction: float = 0.01) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_total = len(labels)
    n_pos = int(labels.sum())
    if n_total == 0 or n_pos == 0:
        return float("nan")
    top_k = max(1, int(math.ceil(n_total * fraction)))
    ef = enrichment_factor(labels, scores, fraction=fraction)
    expected_hits = n_pos * (top_k / n_total)
    max_hits = min(n_pos, top_k)
    max_ef = float(max_hits / expected_hits) if expected_hits > 0 else float("nan")
    if not np.isfinite(ef) or not np.isfinite(max_ef) or max_ef <= 0:
        return float("nan")
    return float(ef / max_ef)


def bedroc_score(labels: np.ndarray, scores: np.ndarray, alpha: float = 80.5) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(labels) == 0 or int(labels.sum()) == 0:
        return float("nan")
    ranked = np.column_stack([scores, labels])
    ranked = ranked[np.argsort(-ranked[:, 0], kind="mergesort")]
    return float(CalcBEDROC(ranked, 1, float(alpha)))


def compute_classification_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "bedroc80_5": bedroc_score(labels, scores, alpha=80.5),
        "ef0_5": enrichment_factor(labels, scores, fraction=0.005),
        "ef1": enrichment_factor(labels, scores, fraction=0.01),
        "nef0_5": normalized_enrichment_factor(labels, scores, fraction=0.005),
        "nef1": normalized_enrichment_factor(labels, scores, fraction=0.01),
        "hit_rate_1pct": topk_hit_rate(labels, scores, fraction=0.01),
    }

