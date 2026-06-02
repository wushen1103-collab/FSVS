from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data import build_or_load_ligand_transformer_embeddings, compute_ligand_fingerprints
from .novelty import canonicalize_smiles


def prepare_bindingdb_binary_table(
    frame: pd.DataFrame,
    *,
    active_threshold_nm: float = 1000.0,
    inactive_threshold_nm: float = 10000.0,
    min_pos: int = 24,
    min_neg: int = 96,
) -> pd.DataFrame:
    table = frame.rename(
        columns={
            "ID1": "drug_id",
            "X1": "raw_smiles",
            "ID2": "target_id",
            "X2": "protein_sequence",
            "Y": "affinity_nm",
        }
    ).copy()
    table["affinity_nm"] = pd.to_numeric(table["affinity_nm"], errors="coerce")
    table = table.dropna(subset=["target_id", "protein_sequence", "raw_smiles", "affinity_nm"])
    table["target_id"] = table["target_id"].astype(str)
    table["protein_sequence"] = table["protein_sequence"].astype(str)
    table["smiles"] = table["raw_smiles"].map(canonicalize_smiles)
    table = table.dropna(subset=["smiles"])

    grouped = (
        table.groupby(["target_id", "smiles"], as_index=False)
        .agg(
            protein_sequence=("protein_sequence", "first"),
            affinity_nm=("affinity_nm", "median"),
        )
    )
    grouped = grouped[(grouped["affinity_nm"] <= active_threshold_nm) | (grouped["affinity_nm"] >= inactive_threshold_nm)].copy()
    grouped["label"] = (grouped["affinity_nm"] <= active_threshold_nm).astype(int)

    counts = grouped.groupby(["target_id", "label"]).size().unstack(fill_value=0)
    eligible = counts[(counts.get(1, 0) >= min_pos) & (counts.get(0, 0) >= min_neg)].index
    grouped = grouped[grouped["target_id"].isin(eligible)].copy()
    grouped = grouped.sort_values(["target_id", "label", "affinity_nm", "smiles"], ascending=[True, False, True, True]).reset_index(drop=True)
    return grouped[["target_id", "protein_sequence", "smiles", "affinity_nm", "label"]]


def summarize_bindingdb_targets(table: pd.DataFrame) -> pd.DataFrame:
    counts = table.groupby(["target_id", "label"]).size().unstack(fill_value=0).rename(columns={0: "n_inactive", 1: "n_active"})
    counts["n_total"] = counts.sum(axis=1)
    counts = counts.reset_index().sort_values(["n_total", "n_active", "target_id"], ascending=[False, False, True]).reset_index(drop=True)
    return counts


def build_or_load_bindingdb_target_dataset(
    *,
    table: pd.DataFrame,
    target_id: str,
    cache_dir: Path,
    nbits: int = 2048,
    n_jobs: int = 8,
    ligand_model_path: Path | None = None,
    ligand_model_device: str = "cuda:0",
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ligand_tag = ligand_model_path.name if ligand_model_path is not None else "none"
    safe_target_id = str(target_id).replace("/", "_")
    cache_path = cache_dir / f"bindingdb_{safe_target_id}_fp{nbits}_lig{ligand_tag}.npz"
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as pack:
                return {key: pack[key] for key in pack.files}
        except Exception:
            cache_path.unlink(missing_ok=True)

    target_table = table.loc[table["target_id"] == target_id].copy()
    if target_table.empty:
        raise KeyError(f"target_id not present in bindingdb table: {target_id}")

    smiles_arr = target_table["smiles"].astype(str).to_numpy()
    labels_arr = target_table["label"].astype(np.int64).to_numpy()
    affinity_arr = target_table["affinity_nm"].astype(np.float64).to_numpy()
    protein_sequence = str(target_table["protein_sequence"].iloc[0])

    fps = compute_ligand_fingerprints(smiles_arr.tolist(), nbits=nbits, n_jobs=n_jobs)
    ligand_x = fps.astype(np.float32)
    if ligand_model_path is not None:
        ligand_embed = build_or_load_ligand_transformer_embeddings(
            smiles=smiles_arr.tolist(),
            model_path=ligand_model_path,
            cache_dir=cache_dir / "ligand_transformer",
            device=ligand_model_device,
        )
        ligand_x = np.concatenate([ligand_x, ligand_embed], axis=1).astype(np.float32, copy=False)

    tmp_path = cache_path.with_suffix(f".{os.getpid()}.staging.npz")
    np.savez_compressed(
        tmp_path,
        target_id=np.asarray([str(target_id)]),
        protein_sequence=np.asarray([protein_sequence]),
        smiles=smiles_arr,
        labels=labels_arr,
        affinity_nm=affinity_arr,
        fps=fps,
        ligand_x=ligand_x,
    )
    os.replace(tmp_path, cache_path)
    return {
        "target_id": np.asarray([str(target_id)]),
        "protein_sequence": np.asarray([protein_sequence]),
        "smiles": smiles_arr,
        "labels": labels_arr,
        "affinity_nm": affinity_arr,
        "fps": fps,
        "ligand_x": ligand_x,
    }

