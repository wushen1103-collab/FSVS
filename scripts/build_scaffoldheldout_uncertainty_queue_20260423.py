from __future__ import annotations

import json
from pathlib import Path


REPO = Path("/home/test/wsk/fsvs_unseen_target_20260422")
TARGETS = [
    "ADRB2",
    "ALDH1",
    "ESR1_ago",
    "ESR1_ant",
    "FEN1",
    "GBA",
    "IDH1",
    "KAT2A",
    "MAPK1",
    "MTORC1",
    "OPRK1",
    "PKM2",
    "PPARG",
    "TP53",
    "VDR",
]
SEEDS = [42, 43, 44]


def main() -> None:
    output_dir = REPO / "outputs" / "analysispack_k8_w4_uniprot_scaffoldheldout_all15_uncertainty"
    log_dir = REPO / "logs" / "analysispack_k8_w4_uniprot_scaffoldheldout_all15_uncertainty_20260423"
    queue: list[dict[str, object]] = []
    for seed in SEEDS:
        for target in TARGETS:
            queue.append(
                {
                    "target_csv": "/home/test/wsk/TASC-VS/data/eval_targets/lit_pcba_targets.csv",
                    "data_root": "/home/test/wsk/TASC-VS/data/lit_pcba/full_data",
                    "hf_model_path": "/home/test/wsk/hf_models/esm2_t6_8m_ur50d",
                    "cache_dir": str(REPO / "cache"),
                    "output_dir": str(output_dir),
                    "holdout_target": target,
                    "support_k": 8,
                    "max_train_inactives": 4000,
                    "max_eval_inactives": 20000,
                    "n_jobs": 32,
                    "batch_size": 2048,
                    "epochs": 4,
                    "lr": 1e-3,
                    "hidden_dim": 256,
                    "seed": seed,
                    "device": "cuda:0",
                    "prototype_weight": 20.0,
                    "calibration_mode": "fixed",
                    "rerank_top_frac": 1.0,
                    "few_shot_mode": "film_proto_hybrid",
                    "train_holdout_mode": "uniprot_id",
                    "hybrid_weight_grid": "4",
                    "hybrid_selection_objective": "bce",
                    "query_filter": "none",
                    "support_split_mode": "scaffold_heldout",
                    "log_path": str(log_dir / f"{target}_seed{seed}.log"),
                }
            )
    queue_path = REPO / "scripts" / "queue_scaffoldheldout_uncertainty_20260423.json"
    queue_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    print(f"queue_path={queue_path}")
    print(f"jobs={len(queue)}")


if __name__ == "__main__":
    main()

