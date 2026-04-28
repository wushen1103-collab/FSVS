from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from .data import TargetRecord, load_target_smiles

QUERY_FILTER_CHOICES = ("none", "purified_exact", "scaffold_novel")


def canonicalize_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def murcko_scaffold_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)


def collect_training_active_references(
    targets: Iterable[TargetRecord],
    holdout_target: str,
) -> tuple[set[str], set[str]]:
    exact_smiles: set[str] = set()
    scaffolds: set[str] = set()
    for target in targets:
        if target.target_id == holdout_target:
            continue
        smiles, labels = load_target_smiles(target.target_dir)
        for smiles_i, label_i in zip(smiles, labels):
            if label_i != 1:
                continue
            canonical = canonicalize_smiles(smiles_i)
            if canonical is None:
                continue
            exact_smiles.add(canonical)
            scaffold = murcko_scaffold_smiles(canonical)
            if scaffold is not None:
                scaffolds.add(scaffold)
    return exact_smiles, scaffolds


def build_query_novelty_mask(
    smiles: np.ndarray,
    mode: str,
    reference_exact_smiles: set[str],
    reference_scaffolds: set[str],
) -> np.ndarray:
    smiles = np.asarray(smiles, dtype=object)
    if mode not in QUERY_FILTER_CHOICES:
        raise ValueError(f"Unknown query filter mode: {mode}")
    if mode == "none":
        return np.ones((len(smiles),), dtype=bool)
    canonical_reference_exact = {canonicalize_smiles(s) for s in reference_exact_smiles}
    canonical_reference_exact.discard(None)

    mask = np.zeros((len(smiles),), dtype=bool)
    for idx, smiles_i in enumerate(smiles.tolist()):
        if mode == "purified_exact":
            canonical = canonicalize_smiles(str(smiles_i))
            mask[idx] = canonical is not None and canonical not in canonical_reference_exact
        elif mode == "scaffold_novel":
            scaffold = murcko_scaffold_smiles(str(smiles_i))
            mask[idx] = scaffold is not None and scaffold not in reference_scaffolds
    return mask

