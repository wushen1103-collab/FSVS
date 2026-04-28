from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path


DUD_E_TARGETS: dict[str, str] = {
    "adrb2": "gpcr",
    "bace1": "enzyme",
    "cp3a4": "enzyme",
    "egfr": "kinase",
    "esr1": "nuclear_receptor",
    "fak1": "kinase",
    "hdac2": "enzyme",
    "jak2": "kinase",
    "mmp13": "enzyme",
    "pparg": "nuclear_receptor",
    "src": "kinase",
    "try1": "enzyme",
}

PDB_THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "U",
}


def download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0:
        return
    curl_path = shutil.which("curl")
    if curl_path:
        cmd = [
            curl_path,
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--http1.1",
            "--insecure",
            "--retry",
            "5",
            "--retry-all-errors",
            "--connect-timeout",
            "30",
            "--output",
            str(output_path),
            url,
        ]
        subprocess.run(cmd, check=True)
        if output_path.exists() and output_path.stat().st_size > 0:
            return
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response, output_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def extract_sequence_from_pdb(pdb_path: Path) -> str:
    residues_by_chain: dict[str, list[str]] = {}
    seen_residues: dict[str, set[tuple[str, str]]] = {}
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            residue_name = line[17:20].strip()
            chain_id = line[21].strip() or "_"
            residue_number = line[22:26].strip()
            insertion_code = line[26].strip()
            residue_key = (residue_number, insertion_code)
            aa = PDB_THREE_TO_ONE.get(residue_name)
            if aa is None:
                continue
            residues_by_chain.setdefault(chain_id, [])
            seen_residues.setdefault(chain_id, set())
            if residue_key in seen_residues[chain_id]:
                continue
            seen_residues[chain_id].add(residue_key)
            residues_by_chain[chain_id].append(aa)
    if not residues_by_chain:
        raise ValueError(f"failed to parse protein sequence from {pdb_path}")
    longest_chain = max(residues_by_chain, key=lambda chain: len(residues_by_chain[chain]))
    return "".join(residues_by_chain[longest_chain])


def extract_smiles(ism_path: Path) -> list[str]:
    smiles: list[str] = []
    with ism_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            smiles.append(line.split()[0])
    return smiles


def prepare_target(
    target_id: str,
    target_group: str,
    downloads_dir: Path,
    extracted_dir: Path,
    output_root: Path,
) -> dict[str, str]:
    tar_path = downloads_dir / f"{target_id}.tar.gz"
    url = f"https://dude.docking.org/targets/{target_id}/{target_id}.tar.gz"
    download_file(url=url, output_path=tar_path)

    target_extract_dir = extracted_dir / target_id
    if not target_extract_dir.exists():
        target_extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as archive:
            archive.extractall(path=target_extract_dir)

    extracted_target_root = target_extract_dir / target_id
    receptor_path = extracted_target_root / "receptor.pdb"
    actives_path = extracted_target_root / "actives_final.ism"
    decoys_path = extracted_target_root / "decoys_final.ism"
    if not receptor_path.exists() or not actives_path.exists() or not decoys_path.exists():
        raise FileNotFoundError(f"incomplete DUD-E package for {target_id}")

    sequence = extract_sequence_from_pdb(receptor_path)
    actives = extract_smiles(actives_path)
    decoys = extract_smiles(decoys_path)

    benchmark_target_dir = output_root / target_id
    benchmark_target_dir.mkdir(parents=True, exist_ok=True)
    (benchmark_target_dir / "actives.smi").write_text("\n".join(actives) + "\n", encoding="utf-8")
    (benchmark_target_dir / "inactives.smi").write_text("\n".join(decoys) + "\n", encoding="utf-8")

    return {
        "target_id": target_id,
        "target_name": target_id.upper(),
        "target_group": target_group,
        "source": "dud_e",
        "pdb_id": "",
        "chain_id": "",
        "uniprot_id": "",
        "protein_sequence": sequence,
        "pocket_id": "",
        "metadata_source_file": str(tar_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--targets", default=",".join(DUD_E_TARGETS))
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    downloads_dir = dataset_root / "downloads"
    extracted_dir = dataset_root / "extracted"
    output_root = dataset_root / "full_data"
    target_csv = dataset_root / "dude_targets.csv"

    target_ids = [target.strip() for target in args.targets.split(",") if target.strip()]
    rows: list[dict[str, str]] = []
    for target_id in target_ids:
        if target_id not in DUD_E_TARGETS:
            raise KeyError(f"unknown target group for DUD-E target {target_id}")
        rows.append(
            prepare_target(
                target_id=target_id,
                target_group=DUD_E_TARGETS[target_id],
                downloads_dir=downloads_dir,
                extracted_dir=extracted_dir,
                output_root=output_root,
            )
        )

    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with target_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "target_id",
                "target_name",
                "target_group",
                "source",
                "pdb_id",
                "chain_id",
                "uniprot_id",
                "protein_sequence",
                "pocket_id",
                "metadata_source_file",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(target_csv)
    print(f"prepared_targets={len(rows)}")


if __name__ == "__main__":
    main()

