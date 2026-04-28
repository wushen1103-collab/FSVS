from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class FiLMPairScorer(nn.Module):
    def __init__(self, ligand_dim: int, target_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.ligand_proj = nn.Sequential(
            nn.Linear(ligand_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
        )
        self.target_proj = nn.Sequential(
            nn.Linear(target_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.film = nn.Linear(hidden_dim, hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def encode_hidden(self, ligand_x: torch.Tensor, target_x: torch.Tensor) -> torch.Tensor:
        ligand_h = self.ligand_proj(ligand_x)
        target_h = self.target_proj(target_x)
        gamma, beta = self.film(target_h).chunk(2, dim=-1)
        modulated = ligand_h * (1.0 + torch.tanh(gamma)) + beta
        hidden = torch.cat([modulated, target_h, modulated * target_h], dim=-1)
        return hidden

    def forward(self, ligand_x: torch.Tensor, target_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encode_hidden(ligand_x, target_x)
        logits = self.head(hidden).squeeze(-1)
        return logits, hidden


def prototype_delta(
    hidden_support: torch.Tensor,
    labels_support: torch.Tensor,
    hidden_query: torch.Tensor,
) -> torch.Tensor:
    pos = hidden_support[labels_support == 1]
    neg = hidden_support[labels_support == 0]
    if len(pos) == 0 or len(neg) == 0:
        return torch.zeros((hidden_query.shape[0],), dtype=hidden_query.dtype, device=hidden_query.device)
    pos_proto = F.normalize(pos.mean(dim=0, keepdim=True), dim=-1)
    neg_proto = F.normalize(neg.mean(dim=0, keepdim=True), dim=-1)
    query_norm = F.normalize(hidden_query, dim=-1)
    return (query_norm @ pos_proto.T).squeeze(-1) - (query_norm @ neg_proto.T).squeeze(-1)


def fit_support_calibration(
    base_support: torch.Tensor,
    delta_support: torch.Tensor,
    labels_support: torch.Tensor,
    steps: int = 100,
) -> tuple[float, float, float]:
    base_w = torch.nn.Parameter(torch.tensor(1.0, device=base_support.device))
    delta_w = torch.nn.Parameter(torch.tensor(10.0, device=base_support.device))
    bias = torch.nn.Parameter(torch.tensor(0.0, device=base_support.device))
    optimizer = torch.optim.LBFGS([base_w, delta_w, bias], max_iter=steps, line_search_fn="strong_wolfe")
    criterion = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        logits = base_w * base_support + delta_w * delta_support + bias
        loss = criterion(logits, labels_support.float())
        loss = loss + 0.02 * (base_w - 1.0).pow(2) + 0.001 * bias.pow(2)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(base_w.detach().cpu()), float(delta_w.detach().cpu()), float(bias.detach().cpu())


def select_prototype_weight(
    base_support: torch.Tensor,
    delta_support: torch.Tensor,
    labels_support: torch.Tensor,
    candidates: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 30.0, 50.0),
) -> float:
    criterion = nn.BCEWithLogitsLoss()
    best_weight = float(candidates[0])
    best_loss = float("inf")
    for candidate in candidates:
        logits = base_support + candidate * delta_support
        loss = float(criterion(logits, labels_support.float()).detach().cpu())
        if loss < best_loss - 1e-8:
            best_loss = loss
            best_weight = float(candidate)
    return best_weight
