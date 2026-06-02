from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fsvs_lit_pcba.data import (  # noqa: E402
    TRAIN_HOLDOUT_MODE_CHOICES,
    TargetRecord,
    build_or_load_target_dataset,
    build_or_load_target_embeddings,
    load_targets_metadata,
    target_matches_holdout,
)
from fsvs_lit_pcba.baselines import support_tanimoto_prototype_scores  # noqa: E402
from fsvs_lit_pcba.hybrid import (  # noqa: E402
    DEFAULT_HYBRID_CANDIDATE_WEIGHTS,
    HYBRID_SELECTION_OBJECTIVES,
    compute_hybrid_scores,
    parse_candidate_weights,
)
from fsvs_lit_pcba.metrics import compute_classification_metrics  # noqa: E402
from fsvs_lit_pcba.model import FiLMPairScorer, prototype_delta, select_prototype_weight  # noqa: E402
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


@dataclass
class PilotConfig:
    target_csv: str
    data_root: str
    hf_model_path: str
    ligand_model_path: str | None
    cache_dir: str
    output_dir: str
    holdout_target: str
    support_k: int
    max_train_inactives: int
    max_eval_inactives: int
    n_jobs: int
    batch_size: int
    epochs: int
    lr: float
    hidden_dim: int
    seed: int
    device: str
    prototype_weight: float
    calibration_mode: str
    rerank_top_frac: float
    query_filter: str
    support_split_mode: str
    few_shot_mode: str
    hybrid_weight_grid: tuple[float, ...]
    hybrid_selection_objective: str
    train_holdout_mode: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_training_arrays(
    targets: list[TargetRecord],
    embeddings: dict[str, np.ndarray],
    cache_dir: Path,
    holdout_target: TargetRecord,
    train_holdout_mode: str,
    max_train_inactives: int,
    n_jobs: int,
    seed: int,
    ligand_model_path: Path | None,
    ligand_model_device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ligand_blocks: list[np.ndarray] = []
    target_blocks: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []
    for target in targets:
        if target_matches_holdout(target, holdout_target, mode=train_holdout_mode):
            continue
        pack = build_or_load_target_dataset(
            target=target,
            cache_dir=cache_dir / "ligand_fps",
            max_inactives=max_train_inactives,
            n_jobs=n_jobs,
            seed=seed,
            ligand_model_path=ligand_model_path,
            ligand_model_device=ligand_model_device,
        )
        fps = pack["ligand_x"].astype(np.float32)
        labels = pack["labels"].astype(np.float32)
        target_embed = np.repeat(embeddings[target.target_id][None, :], repeats=len(labels), axis=0)
        ligand_blocks.append(fps)
        target_blocks.append(target_embed.astype(np.float32))
        label_blocks.append(labels)
    return (
        np.concatenate(ligand_blocks, axis=0),
        np.concatenate(target_blocks, axis=0),
        np.concatenate(label_blocks, axis=0),
    )


def make_loader(
    ligands: np.ndarray,
    targets: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(ligands),
        torch.from_numpy(targets),
        torch.from_numpy(labels),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model: nn.Module,
    device: str,
    epochs: int,
    lr: float,
) -> tuple[nn.Module, list[dict[str, float]]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    history: list[dict[str, float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for ligand_x, target_x, labels in train_loader:
            ligand_x = ligand_x.to(device)
            target_x = target_x.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(ligand_x, target_x)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses: list[float] = []
        with torch.inference_mode():
            for ligand_x, target_x, labels in val_loader:
                ligand_x = ligand_x.to(device)
                target_x = target_x.to(device)
                labels = labels.to(device)
                logits, _ = model(ligand_x, target_x)
                val_losses.append(float(criterion(logits, labels).item()))

        mean_train = float(np.mean(train_losses))
        mean_val = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": mean_train, "val_loss": mean_val})
        if mean_val < best_val:
            best_val = mean_val
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, history


def score_target(
    model: FiLMPairScorer,
    ligand_x: np.ndarray,
    target_embed: np.ndarray,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    target_batch = np.repeat(target_embed[None, :], repeats=len(ligand_x), axis=0).astype(np.float32)
    loader = make_loader(ligand_x.astype(np.float32), target_batch, np.zeros((len(ligand_x),), dtype=np.float32), batch_size, False)
    logits_out: list[np.ndarray] = []
    hidden_out: list[np.ndarray] = []
    with torch.inference_mode():
        for ligands, targets, _ in loader:
            ligands = ligands.to(device)
            targets = targets.to(device)
            logits, hidden = model(ligands, targets)
            logits_out.append(logits.cpu().numpy())
            hidden_out.append(hidden.cpu().numpy())
    return np.concatenate(logits_out, axis=0), np.concatenate(hidden_out, axis=0)


def main() -> None:
    start_time = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--hf-model-path", required=True)
    parser.add_argument("--ligand-model-path", default=None)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--holdout-target", required=True)
    parser.add_argument("--support-k", type=int, default=4)
    parser.add_argument("--max-train-inactives", type=int, default=12000)
    parser.add_argument("--max-eval-inactives", type=int, default=60000)
    parser.add_argument("--n-jobs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prototype-weight", type=float, default=1.0)
    parser.add_argument("--calibration-mode", choices=("fixed", "grid"), default="fixed")
    parser.add_argument("--rerank-top-frac", type=float, default=1.0)
    parser.add_argument("--query-filter", choices=QUERY_FILTER_CHOICES, default="none")
    parser.add_argument("--support-split-mode", choices=SUPPORT_SPLIT_CHOICES, default="random")
    parser.add_argument("--few-shot-mode", choices=("film", "film_proto_hybrid"), default="film")
    parser.add_argument(
        "--train-holdout-mode",
        choices=TRAIN_HOLDOUT_MODE_CHOICES,
        default="target_id",
        help="identity rule used to exclude holdout-related targets from training",
    )
    parser.add_argument(
        "--hybrid-weight-grid",
        type=parse_candidate_weights,
        default=DEFAULT_HYBRID_CANDIDATE_WEIGHTS,
        help="comma-separated candidate weights for film+proto fusion",
    )
    parser.add_argument(
        "--hybrid-selection-objective",
        choices=HYBRID_SELECTION_OBJECTIVES,
        default="bce",
        help="criterion used to select the fusion weight on the support set",
    )
    args = parser.parse_args()
    if args.ligand_model_path in ("", "none", "None"):
        args.ligand_model_path = None
    cfg = PilotConfig(**vars(args))

    set_seed(cfg.seed)
    cache_dir = Path(cfg.cache_dir)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = load_targets_metadata(Path(cfg.target_csv), Path(cfg.data_root))
    target_map = {target.target_id: target for target in targets}
    if cfg.holdout_target not in target_map:
        raise KeyError(f"Unknown holdout target: {cfg.holdout_target}")

    embeddings = build_or_load_target_embeddings(
        targets=targets,
        model_path=Path(cfg.hf_model_path),
        cache_dir=cache_dir / "target_embeddings",
        device=cfg.device,
    )
    train_l, train_t, train_y = build_training_arrays(
        targets=targets,
        embeddings=embeddings,
        cache_dir=cache_dir,
        holdout_target=target_map[cfg.holdout_target],
        train_holdout_mode=cfg.train_holdout_mode,
        max_train_inactives=cfg.max_train_inactives,
        n_jobs=cfg.n_jobs,
        seed=cfg.seed,
        ligand_model_path=Path(cfg.ligand_model_path) if cfg.ligand_model_path else None,
        ligand_model_device=cfg.device,
    )
    tr_idx, va_idx = train_test_split(
        np.arange(len(train_y)),
        test_size=0.1,
        random_state=cfg.seed,
        stratify=train_y.astype(np.int64),
    )
    train_loader = make_loader(train_l[tr_idx], train_t[tr_idx], train_y[tr_idx], cfg.batch_size, True)
    val_loader = make_loader(train_l[va_idx], train_t[va_idx], train_y[va_idx], cfg.batch_size, False)

    target_dim = next(iter(embeddings.values())).shape[0]
    model = FiLMPairScorer(ligand_dim=train_l.shape[1], target_dim=target_dim, hidden_dim=cfg.hidden_dim).to(cfg.device)
    model, history = train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        device=cfg.device,
        epochs=cfg.epochs,
        lr=cfg.lr,
    )

    holdout_pack = build_or_load_target_dataset(
        target=target_map[cfg.holdout_target],
        cache_dir=cache_dir / "ligand_fps_eval",
        max_inactives=cfg.max_eval_inactives,
        n_jobs=cfg.n_jobs,
        seed=cfg.seed,
        ligand_model_path=Path(cfg.ligand_model_path) if cfg.ligand_model_path else None,
        ligand_model_device=cfg.device,
    )
    holdout_ligand_x = holdout_pack["ligand_x"].astype(np.float32)
    holdout_fps = holdout_pack["fps"].astype(np.uint8)
    holdout_labels = holdout_pack["labels"].astype(np.int64)
    holdout_smiles = holdout_pack["smiles"].astype(str)
    if cfg.support_split_mode == "scaffold_heldout":
        support_idx = select_scaffold_heldout_support_indices(
            labels=holdout_labels,
            smiles=holdout_smiles,
            k=cfg.support_k,
            seed=cfg.seed,
        )
    else:
        support_idx = select_random_support_indices(holdout_labels, cfg.support_k, cfg.seed)
    support_mask = np.zeros((len(holdout_labels),), dtype=bool)
    support_mask[support_idx] = True
    support_features = support_similarity_features(
        query_fps=holdout_fps,
        support_fps=holdout_fps[support_idx],
        support_labels=holdout_labels[support_idx],
    )
    novelty_mask = np.ones((len(holdout_labels),), dtype=bool)
    if cfg.query_filter != "none":
        reference_exact_smiles, reference_scaffolds = collect_training_active_references(
            targets=targets,
            holdout_target=cfg.holdout_target,
        )
        novelty_mask = build_query_novelty_mask(
            smiles=holdout_smiles,
            mode=cfg.query_filter,
            reference_exact_smiles=reference_exact_smiles,
            reference_scaffolds=reference_scaffolds,
        )
    if cfg.support_split_mode == "scaffold_heldout":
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
            f"query filter {cfg.query_filter} leaves only one class for "
            f"{cfg.holdout_target} seed={cfg.seed}"
        )

    target_embed = embeddings[cfg.holdout_target]
    base_scores, hidden_all = score_target(
        model=model,
        ligand_x=holdout_ligand_x,
        target_embed=target_embed,
        batch_size=cfg.batch_size,
        device=cfg.device,
    )
    hidden_all_t = torch.from_numpy(hidden_all).to(cfg.device)
    support_delta = prototype_delta(
        hidden_support=hidden_all_t[support_idx],
        labels_support=torch.from_numpy(holdout_labels[support_idx]).to(cfg.device),
        hidden_query=hidden_all_t,
    ).cpu().numpy()
    base_support = torch.from_numpy(base_scores[support_idx]).to(cfg.device)
    delta_support = torch.from_numpy(support_delta[support_idx]).to(cfg.device)
    labels_support = torch.from_numpy(holdout_labels[support_idx]).to(cfg.device)
    if cfg.calibration_mode == "grid":
        delta_weight = select_prototype_weight(
            base_support=base_support,
            delta_support=delta_support,
            labels_support=labels_support,
        )
    else:
        delta_weight = cfg.prototype_weight
    adapted_scores = base_scores.copy()
    if 0.0 < cfg.rerank_top_frac < 1.0:
        top_k = max(1, int(len(base_scores) * cfg.rerank_top_frac))
        top_idx = np.argsort(-base_scores)[:top_k]
        adapted_scores[top_idx] = base_scores[top_idx] + delta_weight * support_delta[top_idx]
    else:
        adapted_scores = base_scores + delta_weight * support_delta

    zero_metrics = compute_classification_metrics(holdout_labels[query_mask], base_scores[query_mask])
    film_metrics = compute_classification_metrics(holdout_labels[query_mask], adapted_scores[query_mask])
    few_shot_scores = adapted_scores
    fusion = {
        "mode": cfg.few_shot_mode,
        "delta_weight": delta_weight,
    }
    proto_metrics = None
    if cfg.few_shot_mode == "film_proto_hybrid":
        proto_scores = support_tanimoto_prototype_scores(
            support_fps=holdout_fps[support_idx],
            support_labels=holdout_labels[support_idx],
            query_fps=holdout_fps,
        )
        proto_metrics = compute_classification_metrics(holdout_labels[query_mask], proto_scores[query_mask])
        few_shot_scores, hybrid_details = compute_hybrid_scores(
            adapted_scores=adapted_scores,
            proto_scores=proto_scores,
            support_idx=support_idx,
            support_labels=holdout_labels[support_idx],
            candidate_weights=cfg.hybrid_weight_grid,
            selection_objective=cfg.hybrid_selection_objective,
        )
        fusion.update(hybrid_details)
    adapted_metrics = compute_classification_metrics(holdout_labels[query_mask], few_shot_scores[query_mask])
    if str(cfg.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - start_time

    payload = {
        "config": asdict(cfg),
        "elapsed_seconds": elapsed_seconds,
        "gpu_hours_one_gpu": elapsed_seconds / 3600.0,
        "train_samples_per_second": float(len(train_y) / elapsed_seconds) if elapsed_seconds > 0 else None,
        "query_samples_per_second": float(query_mask.sum() / elapsed_seconds) if elapsed_seconds > 0 else None,
        "train_samples": int(len(train_y)),
        "holdout_query_samples": int(query_mask.sum()),
        "holdout_query_positives": int(holdout_labels[query_mask].sum()),
        "history": history,
        "zero_shot": zero_metrics,
        "film_only": film_metrics,
        "few_shot": adapted_metrics,
        "delta": {key: adapted_metrics[key] - zero_metrics[key] for key in zero_metrics},
        "calibration": {"delta_weight": delta_weight},
        "fusion": fusion,
        "support_indices": support_idx.tolist(),
        "support_smiles": holdout_smiles[support_idx].tolist(),
        "support_labels": holdout_labels[support_idx].tolist(),
        "analysis_pack_path": f"{cfg.holdout_target}_seed{cfg.seed}_k{cfg.support_k}_analysis.npz",
        "query_filter_stats": {
            "mode": cfg.query_filter,
            "support_split_mode": cfg.support_split_mode,
            "support_size": int(support_mask.sum()),
            "novelty_retained": int(novelty_mask.sum()),
            "within_target_retained": int(within_target_mask.sum()),
            "query_retained": int(query_mask.sum()),
            "query_positives": int(holdout_labels[query_mask].sum()),
        },
    }
    if proto_metrics is not None:
        payload["proto_only"] = proto_metrics
    output_path = output_dir / f"{cfg.holdout_target}_seed{cfg.seed}_k{cfg.support_k}.json"
    analysis_path = output_dir / payload["analysis_pack_path"]
    analysis_staging = analysis_path.with_name(f"{analysis_path.name}.{os.getpid()}.staging.npz")
    analysis_arrays: dict[str, np.ndarray] = {
        "query_indices": np.flatnonzero(query_mask).astype(np.int64),
        "query_labels": holdout_labels[query_mask].astype(np.int8),
        "query_smiles": holdout_smiles[query_mask].astype(str),
        "zero_shot_scores": base_scores[query_mask].astype(np.float32),
        "film_only_scores": adapted_scores[query_mask].astype(np.float32),
        "few_shot_scores": few_shot_scores[query_mask].astype(np.float32),
        "support_zero_shot_scores": base_scores[support_idx].astype(np.float32),
        "support_film_only_scores": adapted_scores[support_idx].astype(np.float32),
        "support_few_shot_scores": few_shot_scores[support_idx].astype(np.float32),
        "max_sim_support_any": support_features["max_sim_support_any"][query_mask].astype(np.float32),
        "max_sim_support_pos": support_features["max_sim_support_pos"][query_mask].astype(np.float32),
        "max_sim_support_neg": support_features["max_sim_support_neg"][query_mask].astype(np.float32),
        "support_indices": support_idx.astype(np.int64),
        "support_smiles": holdout_smiles[support_idx].astype(str),
        "support_labels": holdout_labels[support_idx].astype(np.int8),
    }
    if proto_metrics is not None:
        analysis_arrays["proto_only_scores"] = proto_scores[query_mask].astype(np.float32)
        analysis_arrays["support_proto_only_scores"] = proto_scores[support_idx].astype(np.float32)
    np.savez_compressed(analysis_staging, **analysis_arrays)
    os.replace(analysis_staging, analysis_path)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["zero_shot"], indent=2))
    print(json.dumps(payload["few_shot"], indent=2))
    print(json.dumps(payload["delta"], indent=2))


if __name__ == "__main__":
    main()

