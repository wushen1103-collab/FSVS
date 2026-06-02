from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


@dataclass(frozen=True)
class TargetRecord:
    target_id: str
    target_group: str
    protein_sequence: str
    target_dir: Path
    uniprot_id: str
    source_target_id: str


TRAIN_HOLDOUT_MODE_CHOICES = ("target_id", "uniprot_id", "protein_sequence")


def load_targets_metadata(target_csv: Path, data_root: Path) -> list[TargetRecord]:
    alias_map = {
        "ALDH1A1": "ALDH1",
        "ESR1_AGONIST": "ESR1_ago",
        "ESR1_ANTAGONIST": "ESR1_ant",
    }
    frame = pd.read_csv(target_csv)
    records: list[TargetRecord] = []
    for row in frame.itertuples(index=False):
        target_dir = data_root / alias_map.get(row.target_id, row.target_id)
        if target_dir.exists():
            records.append(
                TargetRecord(
                    target_id=target_dir.name,
                    target_group=row.target_group,
                    protein_sequence=row.protein_sequence,
                    target_dir=target_dir,
                    uniprot_id=getattr(row, "uniprot_id", "") or "",
                    source_target_id=getattr(row, "target_id", target_dir.name),
                )
            )
    return records


def target_matches_holdout(
    target: TargetRecord,
    holdout_target: TargetRecord,
    mode: str = "target_id",
) -> bool:
    if mode == "target_id":
        return target.target_id == holdout_target.target_id
    if mode == "uniprot_id":
        return bool(target.uniprot_id) and target.uniprot_id == holdout_target.uniprot_id
    if mode == "protein_sequence":
        return target.protein_sequence == holdout_target.protein_sequence
    raise ValueError(f"unknown train holdout mode: {mode}")


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _read_smi(path: Path) -> list[str]:
    smiles: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            smiles.append(line.split()[0])
    return smiles


def load_target_smiles(target_dir: Path) -> tuple[list[str], list[int]]:
    actives = _read_smi(target_dir / "actives.smi")
    inactives = _read_smi(target_dir / "inactives.smi")
    smiles = actives + inactives
    labels = [1] * len(actives) + [0] * len(inactives)
    return smiles, labels


def _smiles_to_fp(smiles: str, nbits: int = 2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros((nbits,), dtype=np.uint8)
    bitvect = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=nbits)
    array = np.zeros((nbits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bitvect, array)
    return array


def compute_ligand_fingerprints(
    smiles: list[str],
    nbits: int = 2048,
    n_jobs: int = 8,
) -> np.ndarray:
    fps = Parallel(n_jobs=n_jobs, backend="loky", batch_size=512)(
        delayed(_smiles_to_fp)(smiles_i, nbits) for smiles_i in smiles
    )
    return np.stack(fps, axis=0).astype(np.uint8, copy=False)


def build_or_load_ligand_transformer_embeddings(
    smiles: list[str],
    model_path: Path,
    cache_dir: Path,
    device: str = "cuda:0",
    batch_size: int = 256,
) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = _hash_text(json.dumps(sorted(smiles)))
    cache_path = cache_dir / f"ligand_transformer_{model_path.name}_{cache_key}.npy"
    if cache_path.exists():
        try:
            return np.load(cache_path, allow_pickle=False)
        except Exception:
            cache_path.unlink(missing_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model.eval().to(device)
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(smiles), batch_size):
            batch_smiles = smiles[start : start + batch_size]
            encoded = tokenizer(
                batch_smiles,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            outputs.append(pooled.cpu().numpy().astype(np.float32))
    matrix = np.concatenate(outputs, axis=0)
    tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp_path, matrix)
    os.replace(tmp_path, cache_path)
    return matrix


def build_or_load_target_dataset(
    target: TargetRecord,
    cache_dir: Path,
    nbits: int = 2048,
    n_jobs: int = 8,
    max_inactives: int | None = None,
    seed: int = 0,
    ligand_model_path: Path | None = None,
    ligand_model_device: str = "cuda:0",
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ligand_tag = ligand_model_path.name if ligand_model_path is not None else "none"
    cache_path = cache_dir / f"{target.target_id}_fp{nbits}_lig{ligand_tag}_neg{max_inactives or 'all'}_s{seed}.npz"
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as pack:
                return {key: pack[key] for key in pack.files}
        except Exception:
            cache_path.unlink(missing_ok=True)

    smiles, labels = load_target_smiles(target.target_dir)
    smiles_arr = np.asarray(smiles)
    labels_arr = np.asarray(labels, dtype=np.int64)

    if max_inactives is not None:
        rng = np.random.default_rng(seed)
        pos_idx = np.flatnonzero(labels_arr == 1)
        neg_idx = np.flatnonzero(labels_arr == 0)
        if len(neg_idx) > max_inactives:
            neg_idx = rng.choice(neg_idx, size=max_inactives, replace=False)
        keep_idx = np.concatenate([pos_idx, neg_idx])
        keep_idx.sort()
        smiles_arr = smiles_arr[keep_idx]
        labels_arr = labels_arr[keep_idx]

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
        fps=fps,
        ligand_x=ligand_x,
        labels=labels_arr,
        smiles=smiles_arr,
    )
    os.replace(tmp_path, cache_path)
    return {"fps": fps, "ligand_x": ligand_x, "labels": labels_arr, "smiles": smiles_arr}


def _sequence_windows(sequence: str, max_len: int = 800) -> list[str]:
    if len(sequence) <= max_len:
        return [sequence]
    anchors = [0, max(0, len(sequence) // 2 - max_len // 2), max(0, len(sequence) - max_len)]
    windows: list[str] = []
    for start in anchors:
        window = sequence[start : start + max_len]
        if window not in windows:
            windows.append(window)
    return windows


def build_or_load_target_embeddings(
    targets: list[TargetRecord],
    model_path: Path,
    cache_dir: Path,
    device: str = "cuda:0",
) -> dict[str, np.ndarray]:
    from transformers import AutoTokenizer, EsmModel

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = _hash_text(json.dumps(sorted((t.target_id, t.protein_sequence) for t in targets)))
    cache_path = cache_dir / f"target_embeddings_{cache_key}.npz"
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as pack:
                return {key: pack[key] for key in pack.files}
        except Exception:
            cache_path.unlink(missing_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = EsmModel.from_pretrained(model_path, local_files_only=True)
    model.eval().to(device)
    embeddings: dict[str, np.ndarray] = {}

    with torch.inference_mode():
        for target in targets:
            window_embeds: list[torch.Tensor] = []
            for window in _sequence_windows(target.protein_sequence):
                tokens = tokenizer(
                    window,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1022,
                )
                tokens = {key: value.to(device) for key, value in tokens.items()}
                hidden = model(**tokens).last_hidden_state[:, 1:-1, :]
                window_embeds.append(hidden.mean(dim=1).squeeze(0).cpu())
            embedding = torch.stack(window_embeds, dim=0).mean(dim=0)
            embeddings[target.target_id] = embedding.numpy().astype(np.float32)

    tmp_path = cache_path.with_suffix(f".{os.getpid()}.staging.npz")
    np.savez_compressed(tmp_path, **embeddings)
    os.replace(tmp_path, cache_path)
    return embeddings

