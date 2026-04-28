from __future__ import annotations

import random

import numpy as np

from .novelty import canonicalize_smiles, murcko_scaffold_smiles

SUPPORT_SPLIT_CHOICES = ("random", "scaffold_heldout")


def scaffold_or_smiles_key(smiles: str) -> str | None:
    scaffold = murcko_scaffold_smiles(smiles)
    if scaffold:
        return f"scaffold:{scaffold}"
    canonical = canonicalize_smiles(smiles)
    if canonical:
        return f"smiles:{canonical}"
    return None


def select_random_support_indices(labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)
    if len(pos_idx) <= k or len(neg_idx) <= k:
        raise ValueError(f"support_k={k} is too large for target with {len(pos_idx)} actives / {len(neg_idx)} inactives")
    chosen = np.concatenate(
        [
            rng.choice(pos_idx, size=k, replace=False),
            rng.choice(neg_idx, size=k, replace=False),
        ]
    )
    chosen.sort()
    return chosen


def _select_class_support_from_few_scaffolds(
    indices: np.ndarray,
    smiles: np.ndarray,
    k: int,
    seed: int,
) -> list[int]:
    grouped: dict[str, list[int]] = {}
    for idx in indices.tolist():
        key = scaffold_or_smiles_key(str(smiles[idx]))
        if key is None:
            key = f"idx:{idx}"
        grouped.setdefault(key, []).append(idx)
    if len(indices) <= k:
        raise ValueError(f"class has only {len(indices)} examples, cannot reserve query after support_k={k}")

    rng = random.Random(seed)
    ordered_groups = []
    for key, members in grouped.items():
        members = members.copy()
        rng.shuffle(members)
        ordered_groups.append((key, members, rng.random()))
    ordered_groups.sort(key=lambda item: (-len(item[1]), item[2]))

    chosen: list[int] = []
    for _, members, _ in ordered_groups:
        if len(chosen) >= k:
            break
        take_n = min(k - len(chosen), len(members))
        chosen.extend(members[:take_n])
    if len(chosen) != k:
        raise ValueError(f"could not select {k} support examples from scaffold groups")
    return chosen


def select_scaffold_heldout_support_indices(
    labels: np.ndarray,
    smiles: np.ndarray,
    k: int,
    seed: int,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    smiles = np.asarray(smiles, dtype=object)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)
    chosen = _select_class_support_from_few_scaffolds(pos_idx, smiles, k=k, seed=seed)
    chosen.extend(_select_class_support_from_few_scaffolds(neg_idx, smiles, k=k, seed=seed + 1))
    return np.asarray(sorted(chosen), dtype=np.int64)


def build_support_scaffold_disjoint_query_mask(
    smiles: np.ndarray,
    support_idx: np.ndarray,
) -> np.ndarray:
    smiles = np.asarray(smiles, dtype=object)
    support_idx = np.asarray(support_idx, dtype=np.int64)
    support_keys = {
        key
        for key in (scaffold_or_smiles_key(str(smiles[idx])) for idx in support_idx.tolist())
        if key is not None
    }
    support_mask = np.zeros((len(smiles),), dtype=bool)
    support_mask[support_idx] = True
    query_mask = np.zeros((len(smiles),), dtype=bool)
    for idx, smiles_i in enumerate(smiles.tolist()):
        if support_mask[idx]:
            continue
        key = scaffold_or_smiles_key(str(smiles_i))
        query_mask[idx] = key is not None and key not in support_keys
    return query_mask

