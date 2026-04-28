from __future__ import annotations

import csv
import json
import statistics as stats
from pathlib import Path

import pandas as pd


REPO = Path("/home/test/wsk/fsvs_unseen_target_20260422")
OUTPUTS = REPO / "outputs"
RESULTS = REPO / "results"
TARGET_CSV = Path("/home/test/wsk/TASC-VS/data/eval_targets/lit_pcba_targets.csv")
METRICS = ["auroc", "average_precision", "ef1", "hit_rate_1pct"]
TRAIN_SCALES = [1000, 2000, 4000, 8000, 12000]


def alias_target_id(target_id: str) -> str:
    return {
        "ALDH1A1": "ALDH1",
        "ESR1_AGONIST": "ESR1_ago",
        "ESR1_ANTAGONIST": "ESR1_ant",
    }.get(target_id, target_id)


def load_target_groups() -> dict[str, str]:
    frame = pd.read_csv(TARGET_CSV)
    return {alias_target_id(row.target_id): row.target_group for row in frame.itertuples(index=False)}


def read_model_dir(
    dir_name: str,
    experiment: str,
    method: str,
    metric_key: str = "few_shot",
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted((OUTPUTS / dir_name).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = payload.get("config", {})
        metrics = payload[metric_key]
        row: dict[str, object] = {
            "experiment": experiment,
            "method": method,
            "target": config.get("holdout_target", path.stem),
            "seed": config.get("seed", ""),
            "max_train_inactives": config.get("max_train_inactives", ""),
            "train_samples": payload.get("train_samples", ""),
            "query_samples": payload.get("holdout_query_samples", ""),
            "query_positives": payload.get("holdout_query_positives", ""),
            "elapsed_seconds": payload.get("elapsed_seconds", ""),
            "gpu_hours_one_gpu": payload.get("gpu_hours_one_gpu", ""),
            "cpu_worker_hours_requested": payload.get("cpu_worker_hours_requested", ""),
            "train_samples_per_second": payload.get("train_samples_per_second", ""),
            "query_samples_per_second": payload.get("query_samples_per_second", ""),
            "file": str(path),
        }
        for metric in METRICS:
            row[metric] = metrics.get(metric, "")
        rows.append(row)
    return rows


def read_baseline_dir(dir_name: str, experiment: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted((OUTPUTS / dir_name).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = payload.get("config", {})
        metrics = payload["metrics"]
        row: dict[str, object] = {
            "experiment": experiment,
            "method": config.get("baseline_name", "unknown"),
            "target": config.get("holdout_target", path.stem),
            "seed": config.get("seed", ""),
            "max_train_inactives": "",
            "train_samples": "",
            "query_samples": payload.get("holdout_query_samples", ""),
            "query_positives": payload.get("holdout_query_positives", ""),
            "elapsed_seconds": payload.get("elapsed_seconds", ""),
            "gpu_hours_one_gpu": "",
            "cpu_worker_hours_requested": payload.get("cpu_worker_hours_requested", ""),
            "train_samples_per_second": "",
            "query_samples_per_second": payload.get("query_samples_per_second", ""),
            "file": str(path),
        }
        for metric in METRICS:
            row[metric] = metrics.get(metric, "")
        rows.append(row)
    return rows


def numeric(values: list[object]) -> list[float]:
    numbers: list[float] = []
    for value in values:
        if value in ("", None):
            continue
        numbers.append(float(value))
    return numbers


def summarize(rows: list[dict[str, object]], by: list[str]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row[col] for col in by)
        groups.setdefault(key, []).append(row)
    summaries: list[dict[str, object]] = []
    for key, group_rows in sorted(groups.items(), key=lambda item: item[0]):
        summary: dict[str, object] = {col: value for col, value in zip(by, key)}
        summary["n"] = len(group_rows)
        summary["targets"] = len({row["target"] for row in group_rows})
        for metric in METRICS:
            values = numeric([row.get(metric, "") for row in group_rows])
            summary[f"{metric}_mean"] = sum(values) / len(values) if values else ""
            summary[f"{metric}_std"] = stats.stdev(values) if len(values) > 1 else 0.0 if values else ""
        for field in [
            "train_samples",
            "query_samples",
            "elapsed_seconds",
            "gpu_hours_one_gpu",
            "cpu_worker_hours_requested",
            "train_samples_per_second",
            "query_samples_per_second",
        ]:
            values = numeric([row.get(field, "") for row in group_rows])
            summary[f"{field}_mean"] = sum(values) / len(values) if values else ""
            summary[f"{field}_total"] = sum(values) if values else ""
        summaries.append(summary)
    return summaries


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object, digits: int = 4) -> str:
    if value in ("", None):
        return ""
    return f"{float(value):.{digits}f}"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    target_groups = load_target_groups()

    train_scale_rows: list[dict[str, object]] = []
    for scale in TRAIN_SCALES:
        dirname = f"trainscale_mainprotocol_k8_w4_uniprot_mti{scale}_all15"
        rows = read_model_dir(dirname, "train_scale", "fsvs_hybrid_w4")
        for row in rows:
            row["train_scale"] = scale
            row["target_group"] = target_groups.get(str(row["target"]), "unknown")
        train_scale_rows.extend(rows)

    efficiency_rows: list[dict[str, object]] = []
    efficiency_rows.extend(
        row | {"target_group": target_groups.get(str(row["target"]), "unknown")}
        for row in read_model_dir("trainscale_mainprotocol_k8_w4_uniprot_mti4000_all15", "efficiency", "fsvs_hybrid_w4")
    )
    efficiency_rows.extend(
        row | {"target_group": target_groups.get(str(row["target"]), "unknown")}
        for row in read_baseline_dir("efficiency_mainprotocol_k8_support_baselines_all15_3seed", "efficiency")
    )

    family_rows: list[dict[str, object]] = []
    family_rows.extend(
        row | {"target_group": target_groups.get(str(row["target"]), "unknown")}
        for row in read_model_dir("main3seed_k8_hybrid_singlew4_uniprot_all15", "family_breakdown", "fsvs_hybrid_w4_strict")
    )
    family_rows.extend(
        row | {"target_group": target_groups.get(str(row["target"]), "unknown")}
        for row in read_baseline_dir("baselines_all15_k8_standard", "family_breakdown")
    )

    train_scale_summary = summarize(train_scale_rows, ["train_scale", "method"])
    efficiency_summary = summarize(efficiency_rows, ["method"])
    family_summary = summarize(family_rows, ["target_group", "method"])
    family_target_summary = summarize(family_rows, ["target_group", "target", "method"])

    write_csv(RESULTS / "2026-04-23_train_scale_raw.csv", train_scale_rows)
    write_csv(RESULTS / "2026-04-23_train_scale_summary.csv", train_scale_summary)
    write_csv(RESULTS / "2026-04-23_efficiency_raw.csv", efficiency_rows)
    write_csv(RESULTS / "2026-04-23_efficiency_summary.csv", efficiency_summary)
    write_csv(RESULTS / "2026-04-23_family_breakdown_raw.csv", family_rows)
    write_csv(RESULTS / "2026-04-23_family_breakdown_summary.csv", family_summary)
    write_csv(RESULTS / "2026-04-23_family_breakdown_by_target.csv", family_target_summary)

    lines: list[str] = []
    lines.append("# Reviewer-Safety Supplement Experiments (2026-04-23)")
    lines.append("")
    lines.append("## Completeness")
    for scale in TRAIN_SCALES:
        count = len([row for row in train_scale_rows if row["train_scale"] == scale])
        lines.append(f"- Train-scale max_train_inactives={scale}: {count}/45 runs.")
    lines.append(f"- Efficiency baselines: {len([row for row in efficiency_rows if row['method'] != 'fsvs_hybrid_w4'])}/135 runs.")
    lines.append(f"- Family-wise breakdown rows: {len(family_rows)} raw method-target-seed records.")
    lines.append("")
    lines.append("## Training Data Scale Ablation")
    lines.append("| max train inactives | n | AUROC | AP | EF1 | Hit@1% | train samples | elapsed s/run | GPU h total |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in train_scale_summary:
        lines.append(
            f"| {row['train_scale']} | {row['n']} | {fmt(row['auroc_mean'])} | "
            f"{fmt(row['average_precision_mean'])} | {fmt(row['ef1_mean'])} | "
            f"{fmt(row['hit_rate_1pct_mean'])} | {fmt(row['train_samples_mean'], 1)} | "
            f"{fmt(row['elapsed_seconds_mean'], 2)} | {fmt(row['gpu_hours_one_gpu_total'], 3)} |"
        )
    lines.append("")
    lines.append("## Runtime / Cost Summary")
    lines.append("| method | n | AUROC | AP | EF1 | Hit@1% | elapsed s/run | query/s | GPU h total | CPU worker h total |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    method_order = {"fsvs_hybrid_w4": 0, "proto": 1, "knn": 2, "rf": 3}
    for row in sorted(efficiency_summary, key=lambda r: method_order.get(str(r["method"]), 99)):
        lines.append(
            f"| {row['method']} | {row['n']} | {fmt(row['auroc_mean'])} | "
            f"{fmt(row['average_precision_mean'])} | {fmt(row['ef1_mean'])} | "
            f"{fmt(row['hit_rate_1pct_mean'])} | {fmt(row['elapsed_seconds_mean'], 2)} | "
            f"{fmt(row['query_samples_per_second_mean'], 1)} | {fmt(row['gpu_hours_one_gpu_total'], 3)} | "
            f"{fmt(row['cpu_worker_hours_requested_total'], 3)} |"
        )
    lines.append("")
    lines.append("## Family-Wise Breakdown")
    lines.append("| target group | method | n | targets | AUROC | AP | EF1 | Hit@1% |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in family_summary:
        lines.append(
            f"| {row['target_group']} | {row['method']} | {row['n']} | {row['targets']} | "
            f"{fmt(row['auroc_mean'])} | {fmt(row['average_precision_mean'])} | "
            f"{fmt(row['ef1_mean'])} | {fmt(row['hit_rate_1pct_mean'])} |"
        )
    lines.append("")
    lines.append("## Interpretation Notes")
    lines.append("- The train-scale table tests whether the few-shot adaptation story survives reduced training data rather than relying on maximal pretraining data.")
    lines.append("- The runtime table reports per-run wall time plus GPU-hour/CPU-worker-hour totals from the newly instrumented JSON outputs.")
    lines.append("- The family-wise table checks whether mean performance is driven by one target family or remains visible across enzymes, nuclear receptors, GPCRs, kinases, and the transcription-factor target.")
    lines.append("")
    lines.append("## Files")
    for filename in [
        "2026-04-23_train_scale_summary.csv",
        "2026-04-23_efficiency_summary.csv",
        "2026-04-23_family_breakdown_summary.csv",
        "2026-04-23_family_breakdown_by_target.csv",
        "2026-04-23_reviewer_safety_supplement_summary.md",
    ]:
        lines.append(f"- `{RESULTS / filename}`")

    summary_path = RESULTS / "2026-04-23_reviewer_safety_supplement_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()

