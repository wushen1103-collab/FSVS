from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fsvs_lit_pcba.bindingdb import prepare_bindingdb_binary_table, summarize_bindingdb_targets


REPO = Path("/home/test/wsk/fsvs_unseen_target_20260422")
BINDINGDB_PATH = REPO / "data" / "bindingdb_kd.tab"
SEEDS = [42, 43, 44]


def main() -> None:
    frame = pd.read_csv(BINDINGDB_PATH, sep="\t")
    table = prepare_bindingdb_binary_table(
        frame,
        active_threshold_nm=1000.0,
        inactive_threshold_nm=10000.0,
        min_pos=16,
        min_neg=64,
    )
    target_summary = summarize_bindingdb_targets(table)
    targets = target_summary["target_id"].astype(str).tolist()

    output_dir = REPO / "outputs" / "bindingdb_transfer_k8_w4_uniprot15"
    log_dir = REPO / "logs" / "bindingdb_transfer_k8_w4_uniprot15_20260423"
    queue: list[dict[str, object]] = []
    for seed in SEEDS:
        for target in targets:
            queue.append(
                {
                    "bindingdb_path": str(BINDINGDB_PATH),
                    "target_csv": "/home/test/wsk/TASC-VS/data/eval_targets/lit_pcba_targets.csv",
                    "data_root": "/home/test/wsk/TASC-VS/data/lit_pcba/full_data",
                    "hf_model_path": "/home/test/wsk/hf_models/esm2_t6_8m_ur50d",
                    "cache_dir": str(REPO / "cache"),
                    "output_dir": str(output_dir),
                    "holdout_target": target,
                    "support_k": 8,
                    "active_threshold_nm": 1000.0,
                    "inactive_threshold_nm": 10000.0,
                    "min_pos": 16,
                    "min_neg": 64,
                    "max_train_inactives": 4000,
                    "n_jobs": 32,
                    "batch_size": 2048,
                    "epochs": 4,
                    "lr": 1e-3,
                    "hidden_dim": 256,
                    "seed": seed,
                    "device": "cuda:0",
                    "prototype_weight": 20.0,
                    "calibration_mode": "fixed",
                    "few_shot_mode": "film_proto_hybrid",
                    "train_holdout_mode": "uniprot_id",
                    "hybrid_weight_grid": "4",
                    "hybrid_selection_objective": "bce",
                    "support_split_mode": "random",
                    "log_path": str(log_dir / f"{target}_seed{seed}.log"),
                }
            )

    queue_path = REPO / "scripts" / "queue_bindingdb_transfer_20260423.json"
    summary_path = REPO / "results" / "2026-04-23_bindingdb_transfer_target_summary.csv"
    queue_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    target_summary.to_csv(summary_path, index=False)
    print(f"queue_path={queue_path}")
    print(f"summary_path={summary_path}")
    print(f"targets={len(targets)} jobs={len(queue)}")


if __name__ == "__main__":
    main()

