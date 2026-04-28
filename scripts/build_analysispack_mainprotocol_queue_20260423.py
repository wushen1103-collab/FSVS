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


def base_config() -> dict[str, object]:
    return {
        "target_csv": "/home/test/wsk/TASC-VS/data/eval_targets/lit_pcba_targets.csv",
        "data_root": "/home/test/wsk/TASC-VS/data/lit_pcba/full_data",
        "hf_model_path": "/home/test/wsk/hf_models/esm2_t6_8m_ur50d",
        "cache_dir": str(REPO / "cache"),
        "max_train_inactives": 4000,
        "max_eval_inactives": 20000,
        "n_jobs": 32,
        "batch_size": 2048,
        "epochs": 4,
        "lr": 1e-3,
        "hidden_dim": 256,
        "device": "cuda:0",
        "prototype_weight": 20.0,
        "calibration_mode": "fixed",
        "rerank_top_frac": 1.0,
        "few_shot_mode": "film_proto_hybrid",
        "train_holdout_mode": "uniprot_id",
        "hybrid_weight_grid": "4",
        "hybrid_selection_objective": "bce",
    }


def add_condition(
    queue: list[dict[str, object]],
    *,
    name: str,
    support_k: int,
    query_filter: str,
    support_split_mode: str,
) -> None:
    output_dir = REPO / "outputs" / name
    log_dir = REPO / "logs" / f"{name}_20260423"
    for seed in SEEDS:
        for target in TARGETS:
            cfg = base_config() | {
                "output_dir": str(output_dir),
                "holdout_target": target,
                "support_k": support_k,
                "seed": seed,
                "query_filter": query_filter,
                "support_split_mode": support_split_mode,
                "log_path": str(log_dir / f"{target}_seed{seed}.log"),
            }
            queue.append(cfg)


def main() -> None:
    queue: list[dict[str, object]] = []
    add_condition(
        queue,
        name="analysispack_k8_w4_uniprot_all15",
        support_k=8,
        query_filter="none",
        support_split_mode="random",
    )
    add_condition(
        queue,
        name="analysispack_k8_w4_uniprot_all15_purified_exact",
        support_k=8,
        query_filter="purified_exact",
        support_split_mode="random",
    )
    add_condition(
        queue,
        name="analysispack_k8_w4_uniprot_all15_scaffold_novel",
        support_k=8,
        query_filter="scaffold_novel",
        support_split_mode="random",
    )
    for support_k in [1, 2, 4, 8, 12]:
        add_condition(
            queue,
            name=f"analysispack_k{support_k}_w4_uniprot_scaffoldheldout_all15",
            support_k=support_k,
            query_filter="none",
            support_split_mode="scaffold_heldout",
        )
    path = REPO / "scripts" / "queue_analysispack_mainprotocol_20260423.json"
    path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    print(f"queue_path={path}")
    print(f"jobs={len(queue)}")


if __name__ == "__main__":
    main()

