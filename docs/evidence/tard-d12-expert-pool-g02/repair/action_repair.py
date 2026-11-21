"""Action repair: candidate generation, short-horizon prediction, selection.

Layer: decision. Observation repair can only let an expert use the ability it
already has. Candidate generation plus prediction plus scoring can also produce
a transition no single expert ever learned: front legs can take one expert's
action while the rear legs take another's, and the choice is made by predicting
what each candidate does over the next few control steps.

The predictor is an explicit, trainable module (fit from logged rollouts). Until
it is fitted the oracle reports `predictor_ready=False` instead of pretending to
score with an untrained network.
"""

from __future__ import annotations

import torch
from torch import nn


FRONT_JOINTS = slice(0, 6)   # FL + FR
REAR_JOINTS = slice(6, 12)   # RL + RR
HORIZON_STEPS = 5
STATE_FEATURES = 24


def build_candidates(expert_actions: torch.Tensor) -> tuple[torch.Tensor, list[str]]:
    """Build limb-wise candidates from the top-k expert actions.

    expert_actions # x ∈ ℝ^{n×k×12}
    returns        # x ∈ ℝ^{n×c×12}, labels of length c
    """
    if expert_actions.dim() != 3 or expert_actions.shape[-1] != 12:
        raise ValueError("expert_actions must be [n,k,12]")
    n, k, _ = expert_actions.shape
    candidates = []
    labels = []
    for index in range(k):
        candidates.append(expert_actions[:, index])
        labels.append(f"expert{index}")
    for front in range(k):
        for rear in range(k):
            if front == rear:
                continue
            blended = torch.empty_like(expert_actions[:, 0])
            blended[:, FRONT_JOINTS] = expert_actions[:, front, FRONT_JOINTS]
            blended[:, REAR_JOINTS] = expert_actions[:, rear, REAR_JOINTS]
            candidates.append(blended)
            labels.append(f"front{front}_rear{rear}")
    return torch.stack(candidates, dim=1), labels


class ShortHorizonPredictor(nn.Module):
    """One-step dynamics model, applied H times to score a candidate action.

    Input  : state features (contact, foot z, body tilt, velocity, last action)
    Output : delta of foot z (4), body tilt (2), forward progress (1), support (1)
    """

    def __init__(self, features: int = STATE_FEATURES, hidden: int = 128):
        super().__init__()
        self.features = int(features)
        self.net = nn.Sequential(
            nn.Linear(self.features + 12, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, 8),
        )
        self.register_buffer("fitted", torch.zeros(1, dtype=torch.bool))

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != self.features:
            raise ValueError(f"state must end with {self.features} features")
        if action.shape[-1] != 12:
            raise ValueError("action must be 12-dimensional")
        return self.net(torch.cat((state, action), dim=-1))

    def rollout(self, state: torch.Tensor, action: torch.Tensor,
                steps: int = HORIZON_STEPS) -> torch.Tensor:
        """Accumulate predicted deltas without mutating the caller's state."""
        total = torch.zeros(state.shape[0], 8, device=state.device, dtype=state.dtype)
        current = state
        for _ in range(int(steps)):
            delta = self.forward(current, action)
            total = total + delta
            current = current.clone()
            # state layout is [contact(4), foot_z(4), gravity(3), lin_vel(3),
            # ang_vel(3), |a|(1), a[:6]]: the four foot heights live at 4:8.
            # Writing the tilt delta into 4:6 corrupted the foot heights and made
            # long rollouts diverge (it looked like "the predictor does not
            # extrapolate", but it was a layout bug).
            current[:, 4:8] = current[:, 4:8] + delta[:, 0:4]
        return total


HAZARD_PROGRESS = 0.5
HAZARD_TILT = 2.0
HAZARD_SUPPORT = 2.5


def score_candidates(predicted: torch.Tensor, action: torch.Tensor,
                     previous_action: torch.Tensor,
                     weights: tuple[float, float, float, float] = (1.0, 0.6, 0.4, 0.2),
                     hazard: torch.Tensor | None = None
                     ) -> torch.Tensor:
    """Higher is better.

    predicted       # x ∈ ℝ^{n×c×8}: dz(4) dtilt(2) progress(1) support(1)
    action          # x ∈ ℝ^{n×c×12}
    previous_action # x ∈ ℝ^{n×12}
    hazard          # x ∈ ℝ^{n} in [0,1]: 1 = inside a void/stair block

    Near a void or a step the same progress term is worth less and stability is
    worth more, otherwise the selector prefers a fast candidate that walks into
    the trench.
    """
    if predicted.dim() != 3 or predicted.shape[-1] != 8:
        raise ValueError("predicted must be [n,c,8]")
    w_progress, w_tilt, w_support, w_jerk = weights
    progress = predicted[..., 6]
    tilt = predicted[..., 4:6].abs().sum(-1)
    support = predicted[..., 7]
    jerk = (action - previous_action[:, None, :]).square().sum(-1)

    if hazard is not None:
        if hazard.shape != (predicted.shape[0],):
            raise ValueError("hazard must be [n]")
        h = hazard.clamp(0.0, 1.0)[:, None]
        gp = w_progress * (1.0 + h * (HAZARD_PROGRESS - 1.0))
        gt = w_tilt * (1.0 + h * (HAZARD_TILT - 1.0))
        gs = w_support * (1.0 + h * (HAZARD_SUPPORT - 1.0))
        score = gp * progress - gt * tilt + gs * support - w_jerk * jerk
        return score

    return w_progress * progress - w_tilt * tilt + w_support * support - w_jerk * jerk


def select(candidates: torch.Tensor, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the chosen action and its candidate index."""
    if candidates.shape[:2] != scores.shape:
        raise ValueError("scores must match [n,c]")
    index = scores.argmax(dim=-1)
    chosen = candidates.gather(1, index[:, None, None].expand(-1, 1, candidates.shape[-1])).squeeze(1)
    return chosen, index


def shared_representation(contact: torch.Tensor, landing_xy: torch.Tensor,
                          foot_z: torch.Tensor, support_margin: torch.Tensor,
                          route_scores: torch.Tensor) -> torch.Tensor:
    """Physical semantics shared by teacher (stage 2) and student (stage 3).

    contact        # x ∈ ℝ^{n×4}
    landing_xy     # x ∈ ℝ^{n×4×2}
    foot_z         # x ∈ ℝ^{n×4}
    support_margin # x ∈ ℝ^{n}
    route_scores   # x ∈ ℝ^{n×r}
    returns        # x ∈ ℝ^{n×(4+8+4+1+r)}
    """
    return torch.cat((contact.to(landing_xy.dtype), landing_xy.reshape(landing_xy.shape[0], -1),
                      foot_z, support_margin[:, None], route_scores), dim=-1)
