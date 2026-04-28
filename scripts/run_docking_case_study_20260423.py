from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import AllChem
from vina import Vina

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


CASE_TARGETS = {
    "VDR": {
        "pdb_id": "1DB1",
        "ligand_code": "VDX",
        "chain": "A",
    },
    "ESR1_ant": {
        "pdb_id": "3ERT",
        "ligand_code": "OHT",
        "chain": "A",
    },
}


def download(url: str, path: Path) -> None:
    if path.exists():
        return
    last_error: Exception | None = None
    candidates = [
        (url, True),
        (url, False),
        (url.replace("https://", "http://"), True),
    ]
    for candidate_url, verify in candidates:
        try:
            response = requests.get(candidate_url, timeout=120, verify=verify)
            response.raise_for_status()
            path.write_bytes(response.content)
            return
        except Exception as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def extract_ligand_block(pdb_path: Path, ligand_code: str, out_path: Path, chain_id: str | None = None) -> np.ndarray:
    lines = pdb_path.read_text(encoding="utf-8").splitlines()
    ligand_lines = [
        line
        for line in lines
        if line.startswith(("HETATM", "ATOM"))
        and line[17:20].strip() == ligand_code
        and (chain_id is None or line[21].strip() == chain_id)
    ]
    if not ligand_lines:
        raise RuntimeError(f"ligand code {ligand_code} not found in {pdb_path.name}")
    out_path.write_text("\n".join(ligand_lines) + "\nEND\n", encoding="utf-8")
    coords = np.asarray(
        [[float(line[30:38]), float(line[38:46]), float(line[46:54])] for line in ligand_lines],
        dtype=np.float64,
    )
    return coords


def write_receptor_chain_pdb(pdb_path: Path, out_path: Path, chain_id: str | None = None) -> None:
    lines = pdb_path.read_text(encoding="utf-8").splitlines()
    atom_lines = [
        line
        for line in lines
        if line.startswith("ATOM") and (chain_id is None or line[21].strip() == chain_id)
    ]
    out_path.write_text("\n".join(atom_lines) + "\nTER\nEND\n", encoding="utf-8")


def prepare_receptor(pdb_path: Path, ligand_code: str, work_dir: Path, chain_id: str | None = None) -> tuple[Path, np.ndarray, np.ndarray]:
    work_dir.mkdir(parents=True, exist_ok=True)
    ligand_stub = work_dir / f"{pdb_path.stem}_{ligand_code}_boxligand.pdb"
    coords = extract_ligand_block(pdb_path, ligand_code, ligand_stub, chain_id=chain_id)
    center = coords.mean(axis=0)
    span = coords.max(axis=0) - coords.min(axis=0)
    box_size = np.maximum(span + 8.0, 18.0)
    receptor_source = work_dir / f"{pdb_path.stem}_{chain_id or 'all'}_receptor.pdb"
    if not receptor_source.exists():
        write_receptor_chain_pdb(pdb_path, receptor_source, chain_id=chain_id)
    receptor_base = work_dir / f"{pdb_path.stem}_prepared"
    receptor_pdbqt = receptor_base.with_suffix(".pdbqt")
    if not receptor_pdbqt.exists():
        command = [
            str(REPO_ROOT / ".conda_env" / "bin" / "mk_prepare_receptor.py"),
            "--read_pdb",
            str(receptor_source.resolve()),
            "-o",
            str(receptor_base.resolve()),
            "-p",
            "-a",
            "--default_altloc",
            "A",
            "--box_center",
            *(f"{value:.3f}" for value in center),
            "--box_size",
            *(f"{value:.3f}" for value in box_size),
        ]
        subprocess.run(command, check=True, cwd=str(work_dir))
    return receptor_pdbqt, center, box_size


def smiles_to_ligand_pdbqt(smiles: str, out_path: Path) -> None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid smiles: {smiles}")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=20260423)
    AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    mol_path = out_path.with_suffix(".mol")
    Chem.MolToMolFile(mol, str(mol_path))
    command = [
        str(REPO_ROOT / ".conda_env" / "bin" / "mk_prepare_ligand.py"),
        "-i",
        str(mol_path.resolve()),
        "-o",
        str(out_path.resolve()),
    ]
    subprocess.run(command, check=True, cwd=str(out_path.parent))


def dock_smiles(smiles: str, receptor_pdbqt: Path, center: np.ndarray, box_size: np.ndarray, work_dir: Path, prefix: str) -> float:
    work_dir.mkdir(parents=True, exist_ok=True)
    ligand_pdbqt = work_dir / f"{prefix}.pdbqt"
    if not ligand_pdbqt.exists():
        smiles_to_ligand_pdbqt(smiles, ligand_pdbqt)
    vina = Vina(sf_name="vina")
    vina.set_receptor(str(receptor_pdbqt))
    vina.set_ligand_from_file(str(ligand_pdbqt))
    vina.compute_vina_maps(center=center.tolist(), box_size=box_size.tolist())
    vina.dock(exhaustiveness=16, n_poses=5)
    return float(vina.energies(n_poses=1)[0][0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-hits-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    work_dir = output_dir / "dock_work"
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    hits = pd.read_csv(args.case_hits_csv)
    summary_rows: list[dict[str, object]] = []
    pose_rows: list[dict[str, object]] = []

    for target, pdb_meta in CASE_TARGETS.items():
        target_hits = hits[(hits["target"] == target) & (hits["rank"] <= args.top_n) & (hits["method"].isin(["few_shot", "proto_only", "knn"]))]
        if target_hits.empty:
            continue
        pdb_id = pdb_meta["pdb_id"]
        pdb_path = work_dir / f"{pdb_id}.pdb"
        download(f"https://files.rcsb.org/download/{pdb_id}.pdb", pdb_path)
        receptor_pdbqt, center, box_size = prepare_receptor(
            pdb_path,
            pdb_meta["ligand_code"],
            work_dir / target,
            chain_id=pdb_meta.get("chain"),
        )
        for row in target_hits.itertuples(index=False):
            prefix = f"{target}_{row.method}_rank{row.rank}"
            try:
                score = dock_smiles(str(row.smiles), receptor_pdbqt, center, box_size, work_dir / target, prefix)
            except Exception:
                score = math.nan
            pose_rows.append(
                {
                    "target": target,
                    "method": row.method,
                    "rank": int(row.rank),
                    "label": int(row.label),
                    "smiles": str(row.smiles),
                    "model_score": float(row.score),
                    "vina_score": score,
                }
            )

    pose_frame = pd.DataFrame(pose_rows)
    if not pose_frame.empty:
        grouped = pose_frame.groupby(["target", "method"], dropna=False)
        for (target, method), block in grouped:
            scores = block["vina_score"].dropna().astype(float)
            summary_rows.append(
                {
                    "target": target,
                    "method": method,
                    "n_docked": int(scores.shape[0]),
                    "vina_mean": float(scores.mean()) if len(scores) else math.nan,
                    "vina_median": float(scores.median()) if len(scores) else math.nan,
                    "vina_best": float(scores.min()) if len(scores) else math.nan,
                    "active_fraction": float(block["label"].mean()),
                }
            )

    pd.DataFrame(summary_rows).to_csv(output_dir / "2026-04-23_docking_case_study_summary.csv", index=False)
    pose_frame.to_csv(output_dir / "2026-04-23_docking_case_study_poses.csv", index=False)
    (output_dir / "2026-04-23_docking_case_study_meta.json").write_text(json.dumps(CASE_TARGETS, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

