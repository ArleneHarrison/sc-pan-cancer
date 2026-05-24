"""Three small models we train in the pipeline.

1. SubpopClassifier — MLP head on cell embeddings → cell-type / subpop labels
2. DeconvMLP       — bulk gene-expression → cell-type proportions
3. CoxNN           — bulk features + clinical → survival hazard

All three are tiny (<2M params each), train in minutes on a single V100.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SubpopClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class DeconvMLP(nn.Module):
    """Bulk expression -> cell-type proportions (softmax simplex).

    LayerNorm + smaller hidden + GELU keeps it trainable on ~3000 samples
    when n_genes is in the low thousands (use HVGs / markers, not all 23k).
    """

    def __init__(self, n_genes: int, n_subpops: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, n_subpops),
        )

    def forward(self, x):
        return F.softmax(self.net(x), dim=-1)


class CoxNN(nn.Module):
    """Neural Cox model — outputs log-hazard scalar per patient."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def cox_ph_loss(log_hazard: torch.Tensor, durations: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    """Negative Cox partial log-likelihood with Efron tie handling skipped (Breslow approx)."""
    order = torch.argsort(durations, descending=True)
    log_hazard = log_hazard[order]
    events = events[order]
    log_cumsum = torch.logcumsumexp(log_hazard, dim=0)
    return -((log_hazard - log_cumsum) * events).sum() / events.sum().clamp(min=1)


@torch.no_grad()
def concordance_index(log_hazard: np.ndarray, durations: np.ndarray, events: np.ndarray) -> float:
    """Simple C-index — quadratic time, fine for n < 5000."""
    n = len(durations)
    num = den = 0
    for i in range(n):
        for j in range(n):
            if durations[i] < durations[j] and events[i] == 1:
                den += 1
                if log_hazard[i] > log_hazard[j]:
                    num += 1
                elif log_hazard[i] == log_hazard[j]:
                    num += 0.5
    return num / den if den else float("nan")
