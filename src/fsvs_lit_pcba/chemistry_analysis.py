from __future__ import annotations

import math

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.ML.Cluster import Butina

from .baselines import tanimoto_similarity_matrix
from .novelty import canonicalize_smiles, murcko_scaffold_smiles


def _smiles_to_fp(smiles: str, n_bits: int = 2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)


def _fps_to_similarity_matrix(fps: list) -> np.ndarray:
    n = len(fps)
    sims = np.eye(n, dtype=np.float64)
    for i in range(n):
        row = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        for offset, value in enumerate(row, start=i + 1):
            sims[i, offset] = value
            sims[offset, i] = value
    return sims


def find_activity_cliff_compounds(
    *,
    smiles: list[str] | np.ndarray,
    affinities_nm: np.ndarray,
    similarity_threshold: float = 0.8,
    fold_threshold: float = 100.0,
) -> np.ndarray:
    canonical = [canonicalize_smiles(str(item)) for item in smiles]
    fps = [_smiles_to_fp(item) if item is not None else None for item in canonical]
    flags = np.zeros((len(canonical),), dtype=bool)
    for i in range(len(canonical)):
        if fps[i] is None:
            continue
        for j in range(i + 1, len(canonical)):
            if fps[j] is None:
                continue
            sim = float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
            if sim < similarity_threshold:
                continue
            a_i = max(float(affinities_nm[i]), 1e-12)
            a_j = max(float(affinities_nm[j]), 1e-12)
            fold = max(a_i, a_j) / min(a_i, a_j)
            if fold >= fold_threshold:
                flags[i] = True
                flags[j] = True
    return flags


def compute_top_hit_diversity(
    *,
    smiles: list[str] | np.ndarray,
    scores: np.ndarray,
    top_n: int = 50,
    cluster_threshold: float = 0.6,
) -> dict[str, float]:
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")[:top_n]
    top_smiles = [str(np.asarray(smiles, dtype=object)[idx]) for idx in order]
    canonical = [canonicalize_smiles(item) for item in top_smiles]
    valid = [item for item in canonical if item is not None]
    fps = [_smiles_to_fp(item) for item in valid]
    scaffolds = {
        murcko_scaffold_smiles(item) or item
        for item in valid
    }
    cluster_count = 0
    if fps:
        dists: list[float] = []
        for i in range(1, len(fps)):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend([1.0 - value for value in sims])
        clusters = Butina.ClusterData(dists, len(fps), 1.0 - cluster_threshold, isDistData=True)
        cluster_count = len(clusters)
    return {
        "top_n": int(len(order)),
        "unique_smiles": int(len(set(valid))),
        "unique_scaffolds": int(len(scaffolds)),
        "cluster_count_t0_6": int(cluster_count),
    }


def support_conformal_confidence(
    *,
    query_scores: np.ndarray,
    support_scores: np.ndarray,
    support_labels: np.ndarray,
) -> dict[str, np.ndarray]:
    query_scores = np.asarray(query_scores, dtype=np.float64)
    support_scores = np.asarray(support_scores, dtype=np.float64)
    support_labels = np.asarray(support_labels, dtype=np.int64)
    pos_scores = support_scores[support_labels == 1]
    neg_scores = support_scores[support_labels == 0]
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        raise ValueError("support set must include both positive and negative examples")

    p_active = np.asarray(
        [(1 + np.sum(pos_scores <= score)) / (len(pos_scores) + 1) for score in query_scores],
        dtype=np.float64,
    )
    p_inactive = np.asarray(
        [(1 + np.sum(neg_scores >= score)) / (len(neg_scores) + 1) for score in query_scores],
        dtype=np.float64,
    )
    predicted_label = (p_active >= p_inactive).astype(np.int64)
    confidence = np.abs(p_active - p_inactive)
    credibility = np.maximum(p_active, p_inactive)
    return {
        "p_active": p_active,
        "p_inactive": p_inactive,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "credibility": credibility,
    }


def mean_top_hit_similarity_to_support(
    *,
    query_fps: np.ndarray,
    support_fps: np.ndarray,
    top_indices: np.ndarray,
) -> float:
    sims = tanimoto_similarity_matrix(query_fps=query_fps[np.asarray(top_indices, dtype=np.int64)], support_fps=support_fps)
    return float(sims.max(axis=1).mean()) if len(sims) else float("nan")

