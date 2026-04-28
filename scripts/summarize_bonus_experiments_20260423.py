from __future__ import annotations

import json
import math
import statistics as stats
from pathlib import Path

import numpy as np
import pandas as pd

from fsvs_lit_pcba.chemistry_analysis import (
    compute_top_hit_diversity,
    find_activity_cliff_compounds,
    support_conformal_confidence,
)
from fsvs_lit_pcba.metrics import compute_classification_metrics


REPO = Path("/home/test/wsk/fsvs_unseen_target_20260422")
OUTPUTS = REPO / "outputs"
RESULTS = REPO / "results"
SCAFFOLD_DIR = OUTPUTS / "analysispack_k8_w4_uniprot_scaffoldheldout_all15"
UNCERTAINTY_DIR = OUTPUTS / "analysispack_k8_w4_uniprot_scaffoldheldout_all15_uncertainty"
BINDINGDB_DIR = OUTPUTS / "bindingdb_transfer_k8_w4_uniprot15"
METRICS = ["auroc", "average_precision", "bedroc80_5", "ef0_5", "nef1", "hit_rate_1pct"]


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def stdev(values: list[float]) -> float:
    return float(stats.stdev(values)) if len(values) > 1 else 0.0


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def aggregate_rows(rows: list[dict[str, object]], group_keys: list[str], metrics: list[str]) -> list[dict[str, object]]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    out: list[dict[str, object]] = []
    for key, block in frame.groupby(group_keys, dropna=False):
        if len(group_keys) == 1:
            key = [key]
        row = {col: value for col, value in zip(group_keys, key)}
        row["n"] = int(len(block))
        if "target" in block:
            row["targets"] = int(block["target"].nunique())
        for metric in metrics:
            values = [float(value) for value in block[metric].tolist()]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_std"] = stdev(values)
        out.append(row)
    return out


def load_payloads(output_dir: Path) -> list[dict[str, object]]:
    bundles: list[dict[str, object]] = []
    for json_path in sorted(output_dir.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        bundles.append({"payload": payload, "pack_path": output_dir / payload["analysis_pack_path"]})
    return bundles


def compute_bindingdb_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for bundle in load_payloads(BINDINGDB_DIR):
        payload = bundle["payload"]
        cfg = payload["config"]
        for method in ["zero_shot", "film_only", "proto_only", "few_shot"]:
            if method not in payload:
                continue
            row = {
                "benchmark": "bindingdb_transfer",
                "target": cfg["holdout_target"],
                "seed": cfg["seed"],
                "method": method,
            }
            row.update({metric: float(payload[method][metric]) for metric in METRICS})
            rows.append(row)
    return rows


def compute_diversity_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for bundle in load_payloads(SCAFFOLD_DIR):
        payload = bundle["payload"]
        cfg = payload["config"]
        pack = np.load(bundle["pack_path"], allow_pickle=False)
        for method, key in [("proto_only", "proto_only_scores"), ("few_shot", "few_shot_scores")]:
            if key not in pack.files:
                continue
            top_n = min(50, len(pack["query_smiles"]))
            summary = compute_top_hit_diversity(
                smiles=pack["query_smiles"].astype(str),
                scores=pack[key].astype(np.float64),
                top_n=top_n,
                cluster_threshold=0.6,
            )
            top_order = np.argsort(-pack[key].astype(np.float64), kind="mergesort")[:top_n]
            rows.append(
                {
                    "dataset": "scaffold_heldout",
                    "target": cfg["holdout_target"],
                    "seed": cfg["seed"],
                    "method": method,
                    **summary,
                    "top50_mean_max_sim_support_pos": float(pack["max_sim_support_pos"][top_order].mean()) if len(top_order) else float("nan"),
                    "top50_max_max_sim_support_pos": float(pack["max_sim_support_pos"][top_order].max()) if len(top_order) else float("nan"),
                    "top50_active_fraction": float(pack["query_labels"][top_order].mean()) if len(top_order) else float("nan"),
                }
            )
    return rows


def compute_uncertainty_rows() -> list[dict[str, object]]:
    coverages = [0.05, 0.10, 0.20, 0.50, 1.00]
    rows: list[dict[str, object]] = []
    for bundle in load_payloads(UNCERTAINTY_DIR):
        payload = bundle["payload"]
        cfg = payload["config"]
        pack = np.load(bundle["pack_path"], allow_pickle=False)
        labels = pack["query_labels"].astype(np.int64)
        prevalence = float(labels.mean())
        for method, query_key, support_key in [
            ("proto_only", "proto_only_scores", "support_proto_only_scores"),
            ("few_shot", "few_shot_scores", "support_few_shot_scores"),
        ]:
            if query_key not in pack.files or support_key not in pack.files:
                continue
            confidence = support_conformal_confidence(
                query_scores=pack[query_key].astype(np.float64),
                support_scores=pack[support_key].astype(np.float64),
                support_labels=pack["support_labels"].astype(np.int64),
            )
            ranking = np.argsort(-confidence["confidence"], kind="mergesort")
            errors = confidence["predicted_label"] != labels
            for coverage in coverages:
                top_k = max(1, int(math.ceil(len(labels) * coverage)))
                idx = ranking[:top_k]
                rows.append(
                    {
                        "dataset": "scaffold_heldout",
                        "target": cfg["holdout_target"],
                        "seed": cfg["seed"],
                        "method": method,
                        "coverage": coverage,
                        "error_rate": float(errors[idx].mean()),
                        "positive_rate": float(labels[idx].mean()),
                        "lift_vs_base": float(labels[idx].mean() / prevalence) if prevalence > 0 else float("nan"),
                        "mean_confidence": float(confidence["confidence"][idx].mean()),
                        "mean_credibility": float(confidence["credibility"][idx].mean()),
                    }
                )
    return rows


def compute_cliff_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cliff_specs = [
        ("strict_cliff", 0.8, 100.0),
        ("hard_pair", 0.6, 50.0),
    ]
    for bundle in load_payloads(BINDINGDB_DIR):
        payload = bundle["payload"]
        cfg = payload["config"]
        pack = np.load(bundle["pack_path"], allow_pickle=False)
        all_flags = {
            name: find_activity_cliff_compounds(
                smiles=pack["all_smiles"].astype(str).tolist(),
                affinities_nm=pack["all_affinity_nm"].astype(np.float64),
                similarity_threshold=sim_threshold,
                fold_threshold=fold_threshold,
            )
            for name, sim_threshold, fold_threshold in cliff_specs
        }
        query_idx = pack["query_indices"].astype(np.int64)
        labels = pack["query_labels"].astype(np.int64)
        for subset_name, subset_flags_all in all_flags.items():
            subset_flags = subset_flags_all[query_idx]
            for subset_value, subset_label in [(True, "cliff"), (False, "non_cliff")]:
                mask = subset_flags == subset_value
                if mask.sum() < 20 or len(np.unique(labels[mask])) < 2:
                    continue
                for method, key in [("proto_only", "proto_only_scores"), ("few_shot", "few_shot_scores")]:
                    if key not in pack.files:
                        continue
                    metrics = compute_classification_metrics(labels[mask], pack[key][mask].astype(np.float64))
                    rows.append(
                        {
                            "target": cfg["holdout_target"],
                            "seed": cfg["seed"],
                            "cliff_definition": subset_name,
                            "subset": subset_label,
                            "method": method,
                            "n_query": int(mask.sum()),
                            "positive_rate": float(labels[mask].mean()),
                            **{metric: float(metrics[metric]) for metric in METRICS},
                        }
                    )
    return rows


def build_markdown(
    *,
    bindingdb_summary: list[dict[str, object]],
    diversity_summary: list[dict[str, object]],
    uncertainty_summary: list[dict[str, object]],
    cliff_summary: list[dict[str, object]],
) -> str:
    lines = ["# Bonus Experiment Summary (2026-04-23)", "", "## External BindingDB Transfer"]
    for row in sorted(bindingdb_summary, key=lambda item: str(item["method"])):
        lines.append(
            f"- {row['method']}: AUROC {row['auroc_mean']:.4f}, AP {row['average_precision_mean']:.4f}, "
            f"BEDROC {row['bedroc80_5_mean']:.4f}, EF0.5 {row['ef0_5_mean']:.4f}"
        )
    lines.extend(["", "## Top-Hit Diversity"])
    for row in sorted(diversity_summary, key=lambda item: str(item["method"])):
        lines.append(
            f"- {row['method']}: unique scaffolds {row['unique_scaffolds_mean']:.2f}, "
            f"cluster count {row['cluster_count_t0_6_mean']:.2f}, "
            f"top50 mean max-sim-to-support {row['top50_mean_max_sim_support_pos_mean']:.4f}"
        )
    lines.extend(["", "## Conformal Uncertainty"])
    for row in sorted(uncertainty_summary, key=lambda item: (float(item["coverage"]), str(item["method"]))):
        if float(row["coverage"]) not in {0.05, 0.10, 0.20}:
            continue
        lines.append(
            f"- {row['method']} @ top {int(float(row['coverage']) * 100)}% confidence: "
            f"error {row['error_rate_mean']:.4f}, lift {row['lift_vs_base_mean']:.2f}x, "
            f"credibility {row['mean_credibility_mean']:.4f}"
        )
    lines.extend(["", "## Activity Cliff / Hard Pair"])
    for row in sorted(cliff_summary, key=lambda item: (str(item["cliff_definition"]), str(item["subset"]), str(item["method"]))):
        lines.append(
            f"- {row['cliff_definition']} {row['subset']} {row['method']}: "
            f"AUROC {row['auroc_mean']:.4f}, AP {row['average_precision_mean']:.4f}, "
            f"BEDROC {row['bedroc80_5_mean']:.4f}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    bindingdb_rows = compute_bindingdb_rows()
    bindingdb_summary = aggregate_rows(bindingdb_rows, ["benchmark", "method"], METRICS)
    diversity_rows = compute_diversity_rows()
    diversity_summary = aggregate_rows(
        diversity_rows,
        ["dataset", "method"],
        ["unique_smiles", "unique_scaffolds", "cluster_count_t0_6", "top50_mean_max_sim_support_pos", "top50_max_max_sim_support_pos", "top50_active_fraction"],
    )
    uncertainty_rows = compute_uncertainty_rows()
    uncertainty_summary = aggregate_rows(
        uncertainty_rows,
        ["dataset", "method", "coverage"],
        ["error_rate", "positive_rate", "lift_vs_base", "mean_confidence", "mean_credibility"],
    )
    cliff_rows = compute_cliff_rows()
    cliff_summary = aggregate_rows(cliff_rows, ["cliff_definition", "subset", "method"], METRICS + ["positive_rate", "n_query"])

    write_csv(RESULTS / "2026-04-23_bindingdb_transfer_main_raw.csv", bindingdb_rows)
    write_csv(RESULTS / "2026-04-23_bindingdb_transfer_main_summary.csv", bindingdb_summary)
    write_csv(RESULTS / "2026-04-23_top_hit_diversity_raw.csv", diversity_rows)
    write_csv(RESULTS / "2026-04-23_top_hit_diversity_summary.csv", diversity_summary)
    write_csv(RESULTS / "2026-04-23_conformal_uncertainty_raw.csv", uncertainty_rows)
    write_csv(RESULTS / "2026-04-23_conformal_uncertainty_summary.csv", uncertainty_summary)
    write_csv(RESULTS / "2026-04-23_bindingdb_cliff_raw.csv", cliff_rows)
    write_csv(RESULTS / "2026-04-23_bindingdb_cliff_summary.csv", cliff_summary)
    (RESULTS / "2026-04-23_bonus_experiment_summary.md").write_text(
        build_markdown(
            bindingdb_summary=bindingdb_summary,
            diversity_summary=diversity_summary,
            uncertainty_summary=uncertainty_summary,
            cliff_summary=cliff_summary,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

