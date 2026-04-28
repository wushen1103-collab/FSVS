from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


def tanimoto_similarity_matrix(query_fps: np.ndarray, support_fps: np.ndarray) -> np.ndarray:
    query_bool = np.asarray(query_fps, dtype=bool)
    support_bool = np.asarray(support_fps, dtype=bool)
    intersection = np.logical_and(query_bool[:, None, :], support_bool[None, :, :]).sum(axis=-1)
    union = np.logical_or(query_bool[:, None, :], support_bool[None, :, :]).sum(axis=-1)
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=np.float64),
        where=union > 0,
    )


def support_tanimoto_prototype_scores(
    support_fps: np.ndarray,
    support_labels: np.ndarray,
    query_fps: np.ndarray,
) -> np.ndarray:
    similarities = tanimoto_similarity_matrix(query_fps=query_fps, support_fps=support_fps)
    support_labels = np.asarray(support_labels, dtype=np.int64)
    pos_mask = support_labels == 1
    neg_mask = support_labels == 0
    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        raise ValueError("support set must include both positive and negative examples")
    pos_scores = similarities[:, pos_mask].mean(axis=1)
    neg_scores = similarities[:, neg_mask].mean(axis=1)
    return pos_scores - neg_scores


def support_knn_scores(
    support_fps: np.ndarray,
    support_labels: np.ndarray,
    query_fps: np.ndarray,
    n_neighbors: int = 5,
) -> np.ndarray:
    support_labels = np.asarray(support_labels, dtype=np.int64)
    n_neighbors = max(1, min(int(n_neighbors), len(support_labels)))
    model = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        metric="jaccard",
        algorithm="brute",
    )
    model.fit(np.asarray(support_fps, dtype=bool), support_labels)
    proba = model.predict_proba(np.asarray(query_fps, dtype=bool))
    class_index = int(np.where(model.classes_ == 1)[0][0])
    return proba[:, class_index]


def support_rf_scores(
    support_fps: np.ndarray,
    support_labels: np.ndarray,
    query_fps: np.ndarray,
    seed: int,
    n_estimators: int = 200,
) -> np.ndarray:
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        class_weight="balanced_subsample",
        n_jobs=1,
    )
    model.fit(np.asarray(support_fps, dtype=np.uint8), np.asarray(support_labels, dtype=np.int64))
    proba = model.predict_proba(np.asarray(query_fps, dtype=np.uint8))
    class_index = int(np.where(model.classes_ == 1)[0][0])
    return proba[:, class_index]

