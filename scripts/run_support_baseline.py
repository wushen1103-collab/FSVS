from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fsvs_lit_pcba.baselines import (  # noqa: E402
    support_knn_scores,
    support_rf_scores,
    support_tanimoto_prototype_scores,
)
from fsvs_lit_pcba.data import build_or_load_target_dataset, load_targets_metadata  # noqa: E402
from fsvs_lit_pcba.metrics import compute_classification_metrics  # noqa: E402
from fsvs_lit_pcba.novelty import (  # noqa: E402
    QUERY_FILTER_CHOICES,
    build_query_novelty_mask,
    collect_training_active_references,
)
from fsvs_lit_pcba.posthoc import support_similarity_features  # noqa: E402
from fsvs_lit_pcba.splitters import (  # noqa: E402
    SUPPORT_SPLIT_CHOICES,
    build_support_scaffold_disjoint_query_mask,
    select_random_support_indices,
    select_scaffold_heldout_support_indices,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

def main() -> None:
    start_time = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--holdout-target", required=True)
    parser.add_argument("--support-k", type=int, default=8)
    parser.add_argument("--max-eval-inactives", type=int, default=20000)
    parser.add_argument("--n-jobs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-name", choices=("proto", "knn", "rf"), required=True)
    parser.add_argument("--query-filter", choices=QUERY_FILTER_CHOICES, default="none")
    parser.add_argument("--support-split-mode", choices=SUPPORT_SPLIT_CHOICES, default="random")
    parser.add_argument("--knn-neighbors", type=int, default=5)
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = load_targets_metadata(Path(args.target_csv), Path(args.data_root))
    target_map = {target.target_id: target for target in targets}
    if args.holdout_target not in target_map:
        raise KeyError(f"Unknown holdout target: {args.holdout_target}")

    holdout_pack = build_or_load_target_dataset(
        target=target_map[args.holdout_target],
        cache_dir=Path(args.cache_dir) / "ligand_fps_eval",
        max_inactives=args.max_eval_inactives,
        n_jobs=args.n_jobs,
        seed=args.seed,
        ligand_model_path=None,
    )
    holdout_fps = holdout_pack["fps"].astype(np.uint8)
    holdout_labels = holdout_pack["labels"].astype(np.int64)
    holdout_smiles = holdout_pack["smiles"].astype(str)

    if args.support_split_mode == "scaffold_heldout":
        support_idx = select_scaffold_heldout_support_indices(
            labels=holdout_labels,
            smiles=holdout_smiles,
            k=args.support_k,
            seed=args.seed,
        )
    else:
        support_idx = select_random_support_indices(holdout_labels, args.support_k, args.seed)
    support_mask = np.zeros((len(holdout_labels),), dtype=bool)
    support_mask[support_idx] = True
    support_features = support_similarity_features(
        query_fps=holdout_fps,
        support_fps=holdout_fps[support_idx],
        support_labels=holdout_labels[support_idx],
    )

    novelty_mask = np.ones((len(holdout_labels),), dtype=bool)
    if args.query_filter != "none":
        reference_exact_smiles, reference_scaffolds = collect_training_active_references(
            targets=targets,
            holdout_target=args.holdout_target,
        )
        novelty_mask = build_query_novelty_mask(
            smiles=holdout_smiles,
            mode=args.query_filter,
            reference_exact_smiles=reference_exact_smiles,
            reference_scaffolds=reference_scaffolds,
        )
    if args.support_split_mode == "scaffold_heldout":
        within_target_mask = build_support_scaffold_disjoint_query_mask(
            smiles=holdout_smiles,
            support_idx=support_idx,
        )
    else:
        within_target_mask = ~support_mask
    query_mask = within_target_mask & novelty_mask
    query_labels = holdout_labels[query_mask]
    if len(np.unique(query_labels)) < 2:
        raise ValueError(
            f"query filter {args.query_filter} leaves only one class for "
            f"{args.holdout_target} seed={args.seed}"
        )

    support_fps = holdout_fps[support_idx]
    support_labels = holdout_labels[support_idx]
    if args.baseline_name == "proto":
        scores = support_tanimoto_prototype_scores(
            support_fps=support_fps,
            support_labels=support_labels,
            query_fps=holdout_fps,
        )
    elif args.baseline_name == "knn":
        scores = support_knn_scores(
            support_fps=support_fps,
            support_labels=support_labels,
            query_fps=holdout_fps,
            n_neighbors=args.knn_neighbors,
        )
    else:
        scores = support_rf_scores(
            support_fps=support_fps,
            support_labels=support_labels,
            query_fps=holdout_fps,
            seed=args.seed,
        )

    elapsed_seconds = time.perf_counter() - start_time
    payload = {
        "config": vars(args),
        "elapsed_seconds": elapsed_seconds,
        "cpu_worker_hours_requested": elapsed_seconds * max(args.n_jobs, 1) / 3600.0,
        "query_samples_per_second": float(query_mask.sum() / elapsed_seconds) if elapsed_seconds > 0 else None,
        "holdout_query_samples": int(query_mask.sum()),
        "holdout_query_positives": int(holdout_labels[query_mask].sum()),
        "metrics": compute_classification_metrics(holdout_labels[query_mask], scores[query_mask]),
        "support_indices": support_idx.tolist(),
        "support_labels": support_labels.tolist(),
        "analysis_pack_path": f"{args.holdout_target}_seed{args.seed}_k{args.support_k}_{args.baseline_name}_analysis.npz",
        "query_filter_stats": {
            "mode": args.query_filter,
            "support_split_mode": args.support_split_mode,
            "support_size": int(support_mask.sum()),
            "novelty_retained": int(novelty_mask.sum()),
            "within_target_retained": int(within_target_mask.sum()),
            "query_retained": int(query_mask.sum()),
            "query_positives": int(holdout_labels[query_mask].sum()),
        },
    }
    output_path = output_dir / f"{args.holdout_target}_seed{args.seed}_k{args.support_k}_{args.baseline_name}.json"
    analysis_path = output_dir / payload["analysis_pack_path"]
    analysis_staging = analysis_path.with_name(f"{analysis_path.name}.{os.getpid()}.staging.npz")
    np.savez_compressed(
        analysis_staging,
        query_indices=np.flatnonzero(query_mask).astype(np.int64),
        query_labels=holdout_labels[query_mask].astype(np.int8),
        query_smiles=holdout_smiles[query_mask].astype(str),
        scores=scores[query_mask].astype(np.float32),
        max_sim_support_any=support_features["max_sim_support_any"][query_mask].astype(np.float32),
        max_sim_support_pos=support_features["max_sim_support_pos"][query_mask].astype(np.float32),
        max_sim_support_neg=support_features["max_sim_support_neg"][query_mask].astype(np.float32),
        support_indices=support_idx.astype(np.int64),
        support_smiles=holdout_smiles[support_idx].astype(str),
        support_labels=holdout_labels[support_idx].astype(np.int8),
    )
    os.replace(analysis_staging, analysis_path)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2))


if __name__ == "__main__":
    main()

