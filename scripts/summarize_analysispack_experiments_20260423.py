from __future__ import annotations

import json
import math
import statistics as stats
from pathlib import Path

import numpy as np
import pandas as pd

from fsvs_lit_pcba.data import build_or_load_target_dataset, build_or_load_target_embeddings, load_targets_metadata
from fsvs_lit_pcba.metrics import compute_classification_metrics
from fsvs_lit_pcba.posthoc import brier_score, expected_calibration_error, sigmoid
from fsvs_lit_pcba.baselines import support_knn_scores


REPO = Path("/home/test/wsk/fsvs_unseen_target_20260422")
OUTPUTS = REPO / "outputs"
RESULTS = REPO / "results"
TARGET_CSV = Path("/home/test/wsk/TASC-VS/data/eval_targets/lit_pcba_targets.csv")
DATA_ROOT = Path("/home/test/wsk/TASC-VS/data/lit_pcba/full_data")
HF_MODEL_PATH = Path("/home/test/wsk/hf_models/esm2_t6_8m_ur50d")
SIM_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.000001]
SIM_BIN_LABELS = ["[0.0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"]
MAIN_DIRS = {
    "standard": "analysispack_k8_w4_uniprot_all15",
    "purified_exact": "analysispack_k8_w4_uniprot_all15_purified_exact",
    "scaffold_novel": "analysispack_k8_w4_uniprot_all15_scaffold_novel",
    "scaffold_heldout": "analysispack_k8_w4_uniprot_scaffoldheldout_all15",
}
KSHOT_DIRS = {
    1: "analysispack_k1_w4_uniprot_scaffoldheldout_all15",
    2: "analysispack_k2_w4_uniprot_scaffoldheldout_all15",
    4: "analysispack_k4_w4_uniprot_scaffoldheldout_all15",
    8: "analysispack_k8_w4_uniprot_scaffoldheldout_all15",
    12: "analysispack_k12_w4_uniprot_scaffoldheldout_all15",
}
METRICS = ["auroc", "average_precision", "bedroc80_5", "ef0_5", "ef1", "nef1", "hit_rate_1pct"]
METHOD_BLOCKS = ["zero_shot", "film_only", "proto_only", "few_shot"]


def try_wilcoxon(a: list[float], b: list[float]) -> tuple[float | None, str]:
    try:
        from scipy.stats import wilcoxon

        diffs = [x - y for x, y in zip(a, b)]
        if all(abs(diff) < 1e-12 for diff in diffs):
            return 1.0, "wilcoxon_all_ties"
        return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue), "wilcoxon"
    except Exception:
        wins = sum(1 for x, y in zip(a, b) if x > y)
        losses = sum(1 for x, y in zip(a, b) if x < y)
        n = wins + losses
        if n == 0:
            return 1.0, "sign_all_ties"
        tail = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) / (2**n)
        return min(1.0, 2 * tail), "sign_test"


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def stdev(values: list[float]) -> float:
    return float(stats.stdev(values)) if len(values) > 1 else 0.0


def aggregate_rows(rows: list[dict[str, object]], group_keys: list[str], metrics: list[str]) -> list[dict[str, object]]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    group = frame.groupby(group_keys, dropna=False)
    out: list[dict[str, object]] = []
    for key, block in group:
        row: dict[str, object] = {}
        if len(group_keys) == 1:
            key = [key]
        for col, value in zip(group_keys, key):
            row[col] = value
        row["n"] = int(len(block))
        if "target" in block:
            row["targets"] = int(block["target"].nunique())
        for metric in metrics:
            values = [float(value) for value in block[metric].tolist()]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_std"] = stdev(values)
        out.append(row)
    return out


def paired_rows(
    rows: list[dict[str, object]],
    *,
    row_label: str,
    method_a: str,
    method_b: str,
    metrics: list[str],
) -> list[dict[str, object]]:
    by_key = {(row["target"], row["seed"], row["method"]): row for row in rows}
    pairs = sorted({(row["target"], row["seed"]) for row in rows})
    out: list[dict[str, object]] = []
    for metric in metrics:
        a_vals: list[float] = []
        b_vals: list[float] = []
        for target, seed in pairs:
            row_a = by_key.get((target, seed, method_a))
            row_b = by_key.get((target, seed, method_b))
            if row_a is None or row_b is None:
                continue
            a_vals.append(float(row_a[metric]))
            b_vals.append(float(row_b[metric]))
        if not a_vals:
            continue
        diffs = [a - b for a, b in zip(a_vals, b_vals)]
        p_value, test = try_wilcoxon(a_vals, b_vals)
        out.append(
            {
                "comparison": row_label,
                "method_a": method_a,
                "method_b": method_b,
                "metric": metric,
                "n_pairs": len(a_vals),
                "mean_a": mean(a_vals),
                "mean_b": mean(b_vals),
                "mean_diff": mean(diffs),
                "wins": sum(1 for diff in diffs if diff > 0),
                "losses": sum(1 for diff in diffs if diff < 0),
                "ties": sum(1 for diff in diffs if abs(diff) < 1e-12),
                "p_value": p_value,
                "test": test,
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)


def fmt(value: object, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{float(value):.{digits}f}"


def output_dir_is_complete(dir_name: str, expected: int = 45) -> bool:
    return len(list((OUTPUTS / dir_name).glob("*.json"))) == expected


def load_run_bundle(dir_name: str) -> list[dict[str, object]]:
    bundles: list[dict[str, object]] = []
    for path in sorted((OUTPUTS / dir_name).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        pack_path = OUTPUTS / dir_name / payload["analysis_pack_path"]
        bundles.append(
            {
                "dir_name": dir_name,
                "json_path": path,
                "pack_path": pack_path,
                "payload": payload,
                "config": payload["config"],
            }
        )
    return bundles


def read_main_metric_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset, dir_name in MAIN_DIRS.items():
        for bundle in load_run_bundle(dir_name):
            cfg = bundle["config"]
            payload = bundle["payload"]
            for method in METHOD_BLOCKS:
                if method not in payload:
                    continue
                row = {
                    "dataset": dataset,
                    "method": method,
                    "target": cfg["holdout_target"],
                    "seed": cfg["seed"],
                }
                for metric in METRICS:
                    row[metric] = float(payload[method][metric])
                rows.append(row)
    return rows


def build_target_similarity_map() -> tuple[dict[str, float], dict[str, str]]:
    targets = load_targets_metadata(TARGET_CSV, DATA_ROOT)
    embeddings = build_or_load_target_embeddings(
        targets=targets,
        model_path=HF_MODEL_PATH,
        cache_dir=REPO / "cache" / "target_embeddings",
        device="cuda:0",
    )
    target_vectors = {target.target_id: embeddings[target.target_id].astype(np.float64) for target in targets}
    nearest_similarity: dict[str, float] = {}
    for holdout_target, vector in target_vectors.items():
        vector_norm = np.linalg.norm(vector)
        best = -1.0
        for other_target, other_vector in target_vectors.items():
            if other_target == holdout_target:
                continue
            denom = vector_norm * np.linalg.norm(other_vector)
            similarity = float(np.dot(vector, other_vector) / denom) if denom > 0 else 0.0
            best = max(best, similarity)
        nearest_similarity[holdout_target] = best

    values = pd.Series(nearest_similarity)
    tertiles = pd.qcut(values, q=3, labels=["low", "medium", "high"], duplicates="drop")
    similarity_group = {target: str(tertiles[target]) for target in nearest_similarity}
    return nearest_similarity, similarity_group


def compute_similarity_bin_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset, dir_name in MAIN_DIRS.items():
        for bundle in load_run_bundle(dir_name):
            cfg = bundle["config"]
            pack = np.load(bundle["pack_path"], allow_pickle=False)
            labels = pack["query_labels"].astype(np.int64)
            sim = pack["max_sim_support_pos"].astype(np.float64)
            bin_ids = np.digitize(sim, SIM_BINS[1:], right=False)
            for method, key in [("few_shot", "few_shot_scores"), ("proto_only", "proto_only_scores")]:
                if key not in pack.files:
                    continue
                scores = pack[key].astype(np.float64)
                for bin_id, bin_label in enumerate(SIM_BIN_LABELS):
                    mask = bin_ids == bin_id
                    if mask.sum() < 20 or len(np.unique(labels[mask])) < 2:
                        continue
                    metrics = compute_classification_metrics(labels[mask], scores[mask])
                    row = {
                        "dataset": dataset,
                        "method": method,
                        "sim_bin": bin_label,
                        "target": cfg["holdout_target"],
                        "seed": cfg["seed"],
                        "n_query": int(mask.sum()),
                        "positives": int(labels[mask].sum()),
                    }
                    row.update({metric: float(metrics[metric]) for metric in METRICS})
                    rows.append(row)
    return rows


def compute_protein_similarity_rows(
    main_metric_rows: list[dict[str, object]],
    target_similarity: dict[str, float],
    similarity_group: dict[str, str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in main_metric_rows:
        if row["method"] not in {"few_shot", "proto_only"}:
            continue
        out = dict(row)
        out["nearest_train_target_cosine"] = target_similarity[row["target"]]
        out["protein_similarity_group"] = similarity_group[row["target"]]
        rows.append(out)
    return rows


def compute_kshot_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for support_k, dir_name in KSHOT_DIRS.items():
        for bundle in load_run_bundle(dir_name):
            cfg = bundle["config"]
            payload = bundle["payload"]
            for method in ["proto_only", "few_shot"]:
                if method not in payload:
                    continue
                row = {
                    "support_k": support_k,
                    "method": method,
                    "target": cfg["holdout_target"],
                    "seed": cfg["seed"],
                }
                for metric in METRICS:
                    row[metric] = float(payload[method][metric])
                rows.append(row)
    return rows


def compute_selective_prediction_rows() -> list[dict[str, object]]:
    coverages = [0.05, 0.10, 0.20, 0.50, 1.00]
    rows: list[dict[str, object]] = []
    for dataset, dir_name in MAIN_DIRS.items():
        for bundle in load_run_bundle(dir_name):
            cfg = bundle["config"]
            pack = np.load(bundle["pack_path"], allow_pickle=False)
            labels = pack["query_labels"].astype(np.int64)
            prevalence = float(labels.mean())
            for method, key in [("few_shot", "few_shot_scores"), ("proto_only", "proto_only_scores")]:
                if key not in pack.files:
                    continue
                scores = pack[key].astype(np.float64)
                ranking = np.argsort(-scores, kind="mergesort")
                for coverage in coverages:
                    top_k = max(1, int(math.ceil(len(labels) * coverage)))
                    top_labels = labels[ranking[:top_k]]
                    positive_rate = float(top_labels.mean())
                    rows.append(
                        {
                            "dataset": dataset,
                            "method": method,
                            "coverage": coverage,
                            "target": cfg["holdout_target"],
                            "seed": cfg["seed"],
                            "positive_rate": positive_rate,
                            "lift_vs_base": float(positive_rate / prevalence) if prevalence > 0 else float("nan"),
                            "active_recall": float(top_labels.sum() / labels.sum()) if labels.sum() > 0 else float("nan"),
                        }
                    )
    return rows


def compute_logit_calibration_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset, dir_name in MAIN_DIRS.items():
        for bundle in load_run_bundle(dir_name):
            cfg = bundle["config"]
            pack = np.load(bundle["pack_path"], allow_pickle=False)
            labels = pack["query_labels"].astype(np.int64)
            for method, key in [("zero_shot", "zero_shot_scores"), ("film_only", "film_only_scores")]:
                probs = sigmoid(pack[key].astype(np.float64))
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "target": cfg["holdout_target"],
                        "seed": cfg["seed"],
                        "ece10": expected_calibration_error(labels, probs, n_bins=10),
                        "brier": brier_score(labels, probs),
                    }
                )
    return rows


def choose_case_targets(scaffold_rows: list[dict[str, object]]) -> tuple[str, str]:
    frame = pd.DataFrame(scaffold_rows)
    pivot = frame.pivot_table(index="target", columns="method", values="hit_rate_1pct", aggfunc="mean")
    pivot["delta"] = pivot["few_shot"] - pivot["proto_only"]
    strongest = str(pivot["delta"].idxmax())
    weakest = str(pivot["delta"].idxmin())
    return strongest, weakest


def choose_case_seed(scaffold_rows: list[dict[str, object]], target: str) -> int:
    frame = pd.DataFrame([row for row in scaffold_rows if row["target"] == target and row["method"] == "few_shot"])
    frame = frame.sort_values("hit_rate_1pct").reset_index(drop=True)
    return int(frame.iloc[len(frame) // 2]["seed"])


def compute_case_study_rows(
    target_metadata: dict[str, dict[str, object]],
    scaffold_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    strongest, weakest = choose_case_targets(scaffold_rows)
    case_targets = [("strong", strongest), ("weak", weakest)]
    summary_rows: list[dict[str, object]] = []
    hit_rows: list[dict[str, object]] = []
    scaffold_dir = MAIN_DIRS["scaffold_heldout"]

    for role, target in case_targets:
        seed = choose_case_seed(scaffold_rows, target)
        json_path = OUTPUTS / scaffold_dir / f"{target}_seed{seed}_k8.json"
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        pack = np.load(OUTPUTS / scaffold_dir / payload["analysis_pack_path"], allow_pickle=False)
        query_idx = pack["query_indices"].astype(np.int64)
        labels = pack["query_labels"].astype(np.int64)

        target_record = target_metadata[target]["record"]
        holdout_pack = build_or_load_target_dataset(
            target=target_record,
            cache_dir=REPO / "cache" / "ligand_fps_eval",
            max_inactives=20000,
            n_jobs=32,
            seed=seed,
            ligand_model_path=None,
        )
        support_idx = np.asarray(payload["support_indices"], dtype=np.int64)
        support_labels = np.asarray(payload["support_labels"], dtype=np.int64)
        knn_scores = support_knn_scores(
            support_fps=holdout_pack["fps"][support_idx],
            support_labels=support_labels,
            query_fps=holdout_pack["fps"],
            n_neighbors=5,
        )[query_idx]

        method_scores = {
            "few_shot": pack["few_shot_scores"].astype(np.float64),
            "proto_only": pack["proto_only_scores"].astype(np.float64),
            "knn": knn_scores.astype(np.float64),
        }
        for method, scores in method_scores.items():
            metrics = compute_classification_metrics(labels, scores)
            summary_rows.append(
                {
                    "case_role": role,
                    "target": target,
                    "target_group": target_metadata[target]["group"],
                    "seed": seed,
                    "method": method,
                    **{metric: float(metrics[metric]) for metric in METRICS},
                }
            )
            ranking = np.argsort(-scores, kind="mergesort")[:20]
            for rank, idx in enumerate(ranking, start=1):
                hit_rows.append(
                    {
                        "case_role": role,
                        "target": target,
                        "target_group": target_metadata[target]["group"],
                        "seed": seed,
                        "method": method,
                        "rank": rank,
                        "smiles": str(pack["query_smiles"][idx]),
                        "label": int(labels[idx]),
                        "score": float(scores[idx]),
                        "max_sim_support_pos": float(pack["max_sim_support_pos"][idx]),
                    }
                )

    return summary_rows, hit_rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    completeness = {dir_name: output_dir_is_complete(dir_name) for dir_name in list(MAIN_DIRS.values()) + list(KSHOT_DIRS.values())}
    incomplete = [name for name, ok in completeness.items() if not ok]
    if incomplete:
        raise RuntimeError(f"missing output files for: {incomplete}")

    targets = load_targets_metadata(TARGET_CSV, DATA_ROOT)
    target_metadata = {
        target.target_id: {"record": target, "group": target.target_group}
        for target in targets
    }
    target_similarity, similarity_group = build_target_similarity_map()

    main_metric_rows = read_main_metric_rows()
    main_summary = aggregate_rows(main_metric_rows, ["dataset", "method"], METRICS)
    main_paired: list[dict[str, object]] = []
    for dataset in MAIN_DIRS:
        dataset_rows = [row for row in main_metric_rows if row["dataset"] == dataset]
        main_paired.extend(
            paired_rows(
                dataset_rows,
                row_label=f"{dataset}:few_shot_vs_proto_only",
                method_a="few_shot",
                method_b="proto_only",
                metrics=["bedroc80_5", "ef0_5", "nef1", "hit_rate_1pct", "auroc", "average_precision"],
            )
        )

    molecule_bin_rows = compute_similarity_bin_rows()
    molecule_bin_summary = aggregate_rows(
        molecule_bin_rows,
        ["dataset", "method", "sim_bin"],
        ["auroc", "average_precision", "bedroc80_5", "ef0_5", "nef1", "hit_rate_1pct"],
    )

    protein_similarity_rows = compute_protein_similarity_rows(main_metric_rows, target_similarity, similarity_group)
    protein_similarity_summary = aggregate_rows(
        protein_similarity_rows,
        ["dataset", "method", "protein_similarity_group"],
        ["auroc", "average_precision", "bedroc80_5", "ef0_5", "nef1", "hit_rate_1pct", "nearest_train_target_cosine"],
    )

    kshot_rows = compute_kshot_rows()
    kshot_summary = aggregate_rows(kshot_rows, ["support_k", "method"], METRICS)
    kshot_paired: list[dict[str, object]] = []
    for support_k in sorted(KSHOT_DIRS):
        rows_k = [row for row in kshot_rows if row["support_k"] == support_k]
        kshot_paired.extend(
            paired_rows(
                rows_k,
                row_label=f"k{support_k}:few_shot_vs_proto_only",
                method_a="few_shot",
                method_b="proto_only",
                metrics=["bedroc80_5", "ef0_5", "nef1", "hit_rate_1pct", "auroc", "average_precision"],
            )
        )

    selective_rows = compute_selective_prediction_rows()
    selective_summary = aggregate_rows(selective_rows, ["dataset", "method", "coverage"], ["positive_rate", "lift_vs_base", "active_recall"])

    calibration_rows = compute_logit_calibration_rows()
    calibration_summary = aggregate_rows(calibration_rows, ["dataset", "method"], ["ece10", "brier"])

    scaffold_rows = [row for row in main_metric_rows if row["dataset"] == "scaffold_heldout" and row["method"] in {"few_shot", "proto_only"}]
    case_summary_rows, case_hit_rows = compute_case_study_rows(target_metadata, scaffold_rows)

    write_csv(RESULTS / "2026-04-23_analysispack_main_metrics_summary.csv", main_summary)
    write_csv(RESULTS / "2026-04-23_analysispack_main_paired.csv", main_paired)
    write_csv(RESULTS / "2026-04-23_analysispack_similarity_bin_raw.csv", molecule_bin_rows)
    write_csv(RESULTS / "2026-04-23_analysispack_similarity_bin_summary.csv", molecule_bin_summary)
    write_csv(RESULTS / "2026-04-23_analysispack_protein_similarity_summary.csv", protein_similarity_summary)
    write_csv(RESULTS / "2026-04-23_analysispack_kshot_summary.csv", kshot_summary)
    write_csv(RESULTS / "2026-04-23_analysispack_kshot_paired.csv", kshot_paired)
    write_csv(RESULTS / "2026-04-23_analysispack_selective_prediction_summary.csv", selective_summary)
    write_csv(RESULTS / "2026-04-23_analysispack_logit_calibration_summary.csv", calibration_summary)
    write_csv(RESULTS / "2026-04-23_analysispack_case_study_summary.csv", case_summary_rows)
    write_csv(RESULTS / "2026-04-23_analysispack_case_study_hits.csv", case_hit_rows)

    summary_lines = [
        "# Analysis Pack Experiment Summary (2026-04-23)",
        "",
        "## Coverage",
        f"- Main split analysis directories complete: {all(completeness[name] for name in MAIN_DIRS.values())}",
        f"- K-shot scaffold-heldout directories complete: {all(completeness[name] for name in KSHOT_DIRS.values())}",
        "",
        "## BEDROC / Early Recognition",
        "| dataset | method | BEDROC | EF0.5 | NEF1 | Hit@1% |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in sorted(main_summary, key=lambda item: (item["dataset"], item["method"])):
        summary_lines.append(
            f"| {row['dataset']} | {row['method']} | {fmt(row['bedroc80_5_mean'])} | {fmt(row['ef0_5_mean'])} | "
            f"{fmt(row['nef1_mean'])} | {fmt(row['hit_rate_1pct_mean'])} |"
        )

    summary_lines.extend(
        [
            "",
            "## K-shot Saturation",
            "| k | method | AUROC | BEDROC | EF0.5 | Hit@1% |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(kshot_summary, key=lambda item: (int(item["support_k"]), item["method"])):
        summary_lines.append(
            f"| {int(row['support_k'])} | {row['method']} | {fmt(row['auroc_mean'])} | {fmt(row['bedroc80_5_mean'])} | "
            f"{fmt(row['ef0_5_mean'])} | {fmt(row['hit_rate_1pct_mean'])} |"
        )

    strongest_case = next((row for row in case_summary_rows if row["case_role"] == "strong" and row["method"] == "few_shot"), None)
    weakest_case = next((row for row in case_summary_rows if row["case_role"] == "weak" and row["method"] == "few_shot"), None)
    summary_lines.extend(
        [
            "",
            "## Case Studies",
            f"- Strong case target: {strongest_case['target']} ({strongest_case['target_group']})" if strongest_case else "- Strong case target: ",
            f"- Weak case target: {weakest_case['target']} ({weakest_case['target_group']})" if weakest_case else "- Weak case target: ",
            "",
            "## Files",
            "- `2026-04-23_analysispack_main_metrics_summary.csv`",
            "- `2026-04-23_analysispack_main_paired.csv`",
            "- `2026-04-23_analysispack_similarity_bin_summary.csv`",
            "- `2026-04-23_analysispack_protein_similarity_summary.csv`",
            "- `2026-04-23_analysispack_kshot_summary.csv`",
            "- `2026-04-23_analysispack_kshot_paired.csv`",
            "- `2026-04-23_analysispack_selective_prediction_summary.csv`",
            "- `2026-04-23_analysispack_logit_calibration_summary.csv`",
            "- `2026-04-23_analysispack_case_study_summary.csv`",
            "- `2026-04-23_analysispack_case_study_hits.csv`",
        ]
    )
    (RESULTS / "2026-04-23_analysispack_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("analysispack_summary_written")


if __name__ == "__main__":
    main()

