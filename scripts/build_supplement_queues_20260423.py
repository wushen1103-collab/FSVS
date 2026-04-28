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
TRAIN_SCALES = [1000, 2000, 4000, 8000, 12000]


def build_train_scale_queue() -> Path:
    queue: list[dict[str, object]] = []
    for scale in TRAIN_SCALES:
        output_dir = REPO / "outputs" / f"trainscale_k8_hybrid_w4_uniprot_mti{scale}_all15"
        log_dir = REPO / "logs" / f"trainscale_k8_hybrid_w4_uniprot_mti{scale}_20260423"
        for seed in SEEDS:
            for target in TARGETS:
                queue.append(
                    {
                        "target_csv": "/home/test/wsk/TASC-VS/data/eval_targets/lit_pcba_targets.csv",
                        "data_root": "/home/test/wsk/TASC-VS/data/lit_pcba/full_data",
                        "hf_model_path": "/home/test/wsk/hf_models/esm2_t6_8m_ur50d",
                        "cache_dir": str(REPO / "cache_trainscale_k8_uniprot"),
                        "output_dir": str(output_dir),
                        "holdout_target": target,
                        "support_k": 8,
                        "max_train_inactives": scale,
                        "max_eval_inactives": 60000,
                        "n_jobs": 32,
                        "batch_size": 1024,
                        "epochs": 10,
                        "lr": 1e-3,
                        "hidden_dim": 256,
                        "seed": seed,
                        "device": "cuda:0",
                        "prototype_weight": 1.0,
                        "calibration_mode": "fixed",
                        "rerank_top_frac": 1.0,
                        "query_filter": "none",
                        "support_split_mode": "random",
                        "few_shot_mode": "film_proto_hybrid",
                        "train_holdout_mode": "uniprot_id",
                        "hybrid_weight_grid": "4",
                        "hybrid_selection_objective": "bce",
                        "log_path": str(log_dir / f"{target}_seed{seed}.log"),
                    }
                )
    path = REPO / "scripts" / "queue_trainscale_k8_hybrid_w4_uniprot_20260423.json"
    path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return path


def build_efficiency_baseline_commands() -> Path:
    commands: list[str] = []
    baselines = ["proto", "knn", "rf"]
    for seed in SEEDS:
        for target in TARGETS:
            for baseline in baselines:
                log_path = REPO / "logs" / "efficiency_k8_support_baselines_20260423" / f"{target}_seed{seed}_{baseline}.log"
                command = (
                    f"PYTHONPATH={REPO}/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                    f"{REPO}/.conda_env/bin/python {REPO}/scripts/run_support_baseline.py "
                    f"--target-csv /home/test/wsk/TASC-VS/data/eval_targets/lit_pcba_targets.csv "
                    f"--data-root /home/test/wsk/TASC-VS/data/lit_pcba/full_data "
                    f"--cache-dir {REPO}/cache_efficiency_baselines_20260423 "
                    f"--output-dir {REPO}/outputs/efficiency_k8_support_baselines_all15_3seed "
                    f"--holdout-target {target} --support-k 8 --max-eval-inactives 60000 "
                    f"--n-jobs 8 --seed {seed} --baseline-name {baseline} "
                    f"--query-filter none --support-split-mode random > {log_path} 2>&1"
                )
                commands.append(command)
    path = REPO / "scripts" / "commands_efficiency_support_baselines_20260423.txt"
    path.write_text("\n".join(commands) + "\n", encoding="utf-8")
    return path


def main() -> None:
    (REPO / "scripts").mkdir(parents=True, exist_ok=True)
    (REPO / "logs" / "efficiency_k8_support_baselines_20260423").mkdir(parents=True, exist_ok=True)
    train_queue = build_train_scale_queue()
    baseline_commands = build_efficiency_baseline_commands()
    print(f"train_scale_queue={train_queue}")
    print(f"train_scale_jobs={len(json.loads(train_queue.read_text(encoding='utf-8')))}")
    print(f"baseline_commands={baseline_commands}")
    print(f"baseline_jobs={len(baseline_commands.read_text(encoding='utf-8').splitlines())}")


if __name__ == "__main__":
    main()

