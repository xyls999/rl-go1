"""Learned candidate selector: a small MLP that replaces the hand-set weights.

Input per candidate: state (24) ⊕ action (12) ⊕ predicted horizon delta (8) ⊕
hazard (1) = 45 features. Output: one scalar score; the highest score wins.

It is initialised by imitating the hand-written rule, so training starts from
exactly today's behaviour and then improves it by back-propagating the horizon
objective through the frozen predictor.
"""

from __future__ import annotations

import torch
from torch import nn

try:  # package import
    from .action_repair import (HAZARD_PROGRESS, HAZARD_SUPPORT, HAZARD_TILT,
                                score_candidates)
except ImportError:  # flat import for scripts and tests
    from action_repair import (HAZARD_PROGRESS, HAZARD_SUPPORT, HAZARD_TILT,
                               score_candidates)

FEATURES = 24 + 12 + 8 + 1
BASE_WEIGHTS = (1.0, 0.6, 0.4, 0.2)


class LearnedSelector(nn.Module):
    def __init__(self, features: int = FEATURES, hidden: int = 64):
        super().__init__()
        self.features = int(features)
        self.net = nn.Sequential(
            nn.Linear(self.features, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, 1),
        )
        self.register_buffer("trained", torch.zeros(1, dtype=torch.bool))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.features:
            raise ValueError(f"selector expects {self.features} features")
        return self.net(features).squeeze(-1)


def candidate_features(state: torch.Tensor, candidates: torch.Tensor,
                       predicted: torch.Tensor, hazard: torch.Tensor | None
                       ) -> torch.Tensor:
    """state # x ∈ ℝ^{n×24}, candidates # x ∈ ℝ^{n×c×12}, predicted # x ∈ ℝ^{n×c×8}."""
    n, c, _ = candidates.shape
    state_rep = state[:, None, :].expand(n, c, state.shape[-1])
    if hazard is None:
        h = torch.zeros(n, c, 1, device=state.device, dtype=state.dtype)
    else:
        h = hazard[:, None, None].expand(n, c, 1)
    return torch.cat((state_rep, candidates, predicted, h), dim=-1)


def rule_scores(candidates: torch.Tensor, predicted: torch.Tensor,
                previous_action: torch.Tensor, hazard: torch.Tensor | None
                ) -> torch.Tensor:
    """The hand-written baseline, reused as the imitation target."""
    return score_candidates(predicted, candidates, previous_action, hazard=hazard)


def imitate_rule(selector: LearnedSelector, steps: int = 1500, batch: int = 256,
                 lr: float = 3e-3, seed: int = 0) -> float:
    """Fit the selector to reproduce the rule ordering on random candidates."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(selector.parameters(), lr=lr)
    last = float("nan")
    for _ in range(steps):
        state = torch.randn(batch, 24)
        state[:, 0:4] = (torch.rand(batch, 4) > 0.5).float()      # contact flags
        state[:, 4:8] = torch.rand(batch, 4) * 0.4                # foot heights
        hazard = (torch.rand(batch) > 0.5).float()
        candidates = torch.randn(batch, 4, 12) * 0.8
        predicted = torch.randn(batch, 4, 8) * 0.05
        previous = torch.randn(batch, 12) * 0.8
        target = rule_scores(candidates, predicted, previous, hazard)
        target = target - target.mean(dim=-1, keepdim=True)
        target = target / target.std(dim=-1, keepdim=True).clamp_min(1e-6)
        feats = candidate_features(state, candidates, predicted, hazard)
        scores = selector(feats)
        scores = scores - scores.mean(dim=-1, keepdim=True)
        scores = scores / scores.std(dim=-1, keepdim=True).clamp_min(1e-6)
        loss = torch.nn.functional.mse_loss(scores, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = loss.item()
    selector.trained.fill_(True)
    return last


def horizon_objective(candidates: torch.Tensor, predicted: torch.Tensor,
                      previous_action: torch.Tensor, hazard: torch.Tensor | None
                      ) -> torch.Tensor:
    """Per-candidate differentiable objective: progress up, tilt/jerk down."""
    progress = predicted[..., 6]
    tilt = predicted[..., 4:6].abs().sum(-1)
    support = predicted[..., 7]
    jerk = (candidates - previous_action[:, None, :]).square().sum(-1)
    w_progress, w_tilt, w_support, w_jerk = BASE_WEIGHTS
    if hazard is None:
        return w_progress * progress - w_tilt * tilt + w_support * support - w_jerk * jerk
    h = hazard[:, None].clamp(0.0, 1.0)
    gp = w_progress * (1.0 + h * (HAZARD_PROGRESS - 1.0))
    gt = w_tilt * (1.0 + h * (HAZARD_TILT - 1.0))
    gs = w_support * (1.0 + h * (HAZARD_SUPPORT - 1.0))
    return gp * progress - gt * tilt + gs * support - w_jerk * jerk
