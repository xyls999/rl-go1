"""Meta-selector: choose WHICH expert drives, hold it, learn from survival.

Difference from the per-step candidate repair:
  * one decision per commitment window (default 10 control steps = 0.2 s),
  * the chosen expert drives the whole 12-dim action (no front/rear splitting),
  * the policy is trained by REINFORCE from real episodes: progress pays,
    falling is charged, and the log-probabilities of the chosen experts are
    the only thing updated.

The output of a completed run is the expert-usage trajectory.
"""

from __future__ import annotations

import torch
from torch import nn

EXPERTS = 8
FEATURES = 26          # route scores (8) + contact (4) + foot z (4) + gravity (3)
                       # + lin vel (3) + ang vel (3) + hazard (1)
COMMIT_STEPS = 10


class MetaSelector(nn.Module):
    def __init__(self, features: int = FEATURES, hidden: int = 64,
                 experts: int = EXPERTS):
        super().__init__()
        self.features = int(features)
        self.experts = int(experts)
        self.net = nn.Sequential(
            nn.Linear(self.features, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, self.experts),
        )
        self.register_buffer("trained", torch.zeros(1, dtype=torch.bool))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.features:
            raise ValueError(f"meta selector expects {self.features} features")
        return self.net(features)

    def act(self, features: torch.Tensor, generator: torch.Generator | None = None
            ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (expert index, log-probability of that index)."""
        logits = self.forward(features)
        probs = torch.softmax(logits, dim=-1)
        if generator is None:
            index = torch.multinomial(probs, 1).squeeze(1)
        else:
            index = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        logp = torch.log_softmax(logits, dim=-1).gather(1, index[:, None]).squeeze(1)
        return index, logp


def build_features(route_scores: torch.Tensor, contact: torch.Tensor,
                   foot_z: torch.Tensor, gravity: torch.Tensor,
                   lin_vel: torch.Tensor, ang_vel: torch.Tensor,
                   hazard: torch.Tensor) -> torch.Tensor:
    """Assemble the 26-dim decision feature.

    route_scores # x ∈ ℝ^{n×8}  collapse of the 13 region scores to 8 teachers
    contact      # x ∈ ℝ^{n×4}
    foot_z       # x ∈ ℝ^{n×4}
    gravity      # x ∈ ℝ^{n×3}
    lin_vel      # x ∈ ℝ^{n×3}
    ang_vel      # x ∈ ℝ^{n×3}
    hazard       # x ∈ ℝ^{n}
    """
    n = route_scores.shape[0]
    for name, tensor, width in (("contact", contact, 4), ("foot_z", foot_z, 4),
                                ("gravity", gravity, 3), ("lin_vel", lin_vel, 3),
                                ("ang_vel", ang_vel, 3)):
        if tensor.shape != (n, width):
            raise ValueError(f"{name} must be [{n},{width}]")
    if hazard.shape != (n,):
        raise ValueError("hazard must be [n]")
    if route_scores.shape[1] != EXPERTS:
        raise ValueError("route_scores must be collapsed to one score per expert")
    return torch.cat((route_scores, contact.to(route_scores.dtype), foot_z, gravity,
                      lin_vel, ang_vel, hazard[:, None]), dim=-1)


class CommitWindow:
    """Hold the chosen expert for `steps` control ticks."""

    def __init__(self, num_envs: int, steps: int = COMMIT_STEPS, device=None):
        if steps < 1:
            raise ValueError("commitment window must be at least one step")
        self.steps = int(steps)
        self.age = torch.full((num_envs,), self.steps, dtype=torch.long, device=device)
        self.expert = torch.zeros(num_envs, dtype=torch.long, device=device)

    def ready(self) -> torch.Tensor:
        """True where a new decision is allowed this tick."""
        return self.age >= self.steps

    def commit(self, index: torch.Tensor, mask: torch.Tensor) -> None:
        self.expert = torch.where(mask, index, self.expert)
        self.age = torch.where(mask, torch.zeros_like(self.age), self.age)

    def tick(self) -> None:
        self.age = self.age + 1

    def reset(self, ids: torch.Tensor) -> None:
        self.age[ids] = self.steps


def episode_reward(progress: torch.Tensor, died: torch.Tensor, survived_bonus: float = 0.5,
                   death_penalty: float = 5.0) -> torch.Tensor:
    """Progress pays, death is charged. Progress is in metres."""
    return progress - death_penalty * died.to(progress.dtype) + survived_bonus * (~died).to(progress.dtype)


def reinforce_loss(logps: torch.Tensor, reward: torch.Tensor,
                   baseline: torch.Tensor | None = None) -> torch.Tensor:
    """logps # x ∈ ℝ^{n×d} decisions per env, reward # x ∈ ℝ^{n} per env."""
    if logps.dim() != 2 or reward.shape != (logps.shape[0],):
        raise ValueError("logps must be [n,d] and reward [n]")
    advantage = reward if baseline is None else reward - baseline
    advantage = advantage - advantage.mean()
    std = advantage.std().clamp_min(1e-6)
    advantage = advantage / std
    return -(logps.sum(dim=1) * advantage).mean()


def usage_trajectory(indices: list[int], names: list[str]) -> list[dict]:
    """Turn a completed run's expert sequence into a run-length report."""
    if not indices:
        return []
    runs = []
    start = 0
    for i in range(1, len(indices) + 1):
        if i == len(indices) or indices[i] != indices[start]:
            runs.append({"expert": names[indices[start]], "from_decision": start,
                         "to_decision": i - 1, "decisions": i - start})
            start = i
    return runs
