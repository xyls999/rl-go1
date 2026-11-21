"""Observation repair: footfall-aware routing with hysteresis.

Layer: input. The router answers "which expert's terrain is the robot actually
about to be on", using the four feet rather than the body centre, and it refuses
to switch on noise.

Foot order is FL, FR, RL, RR everywhere in this repository.
"""

from __future__ import annotations

import torch


FRONT_WEIGHT = 0.35
REAR_WEIGHT = 0.15
SWITCH_MARGIN = 0.05
MIN_DWELL = 3
STANCE_FORCE_N = 1.0


def predict_footfalls(foot_xy: torch.Tensor, contact: torch.Tensor,
                      velocity_xy: torch.Tensor, hip_xy: torch.Tensor,
                      swing_time_left: torch.Tensor, stance_time: torch.Tensor,
                      gain: float = 0.25) -> torch.Tensor:
    """Raibert-style landing prediction for every foot.

    foot_xy          # x ∈ ℝ^{n×4×2}
    contact          # x ∈ ℝ^{n×4}   bool, True = in stance
    velocity_xy      # x ∈ ℝ^{n×2}
    hip_xy           # x ∈ ℝ^{n×4×2}
    swing_time_left  # x ∈ ℝ^{n×4}   seconds remaining in swing
    stance_time      # x ∈ ℝ^{n}     seconds per stance phase
    returns          # x ∈ ℝ^{n×4×2} predicted landing positions
    """
    if foot_xy.dim() != 3 or foot_xy.shape[-2:] != (4, 2):
        raise ValueError("foot_xy must be [n,4,2]")
    if contact.shape != foot_xy.shape[:-1]:
        raise ValueError("contact must be [n,4]")
    if velocity_xy.shape != (foot_xy.shape[0], 2):
        raise ValueError("velocity_xy must be [n,2]")
    if hip_xy.shape != foot_xy.shape:
        raise ValueError("hip_xy must be [n,4,2]")
    if swing_time_left.shape != foot_xy.shape[:-1]:
        raise ValueError("swing_time_left must be [n,4]")
    if stance_time.shape != (foot_xy.shape[0],):
        raise ValueError("stance_time must be [n]")

    v = velocity_xy[:, None, :]
    travel = v * swing_time_left[..., None] + 0.5 * v * stance_time[:, None, None]
    swing_landing = hip_xy + travel + gain * v
    return torch.where(contact[..., None], foot_xy, swing_landing)


def region_scores(landing_xy: torch.Tensor, regions: torch.Tensor,
                  forward_axis: torch.Tensor) -> torch.Tensor:
    """Match score per route region from the four predicted landings.

    landing_xy   # x ∈ ℝ^{n×4×2}
    regions      # x ∈ ℝ^{r×2}  [start, end) along the course axis
    forward_axis # x ∈ ℝ^{n×2}  unit course direction in the local frame
    returns      # x ∈ ℝ^{n×r}
    """
    if regions.dim() != 2 or regions.shape[-1] != 2:
        raise ValueError("regions must be [r,2]")
    along = (landing_xy * forward_axis[:, None, :]).sum(-1)  # x ∈ ℝ^{n×4}
    inside = (along[..., None] >= regions[:, 0]) & (along[..., None] < regions[:, 1])
    weights = torch.tensor([FRONT_WEIGHT, FRONT_WEIGHT, REAR_WEIGHT, REAR_WEIGHT],
                           dtype=landing_xy.dtype, device=landing_xy.device)
    return (inside.to(landing_xy.dtype) * weights[None, :, None]).sum(1)


class HysteresisRouter:
    """Pick the region index, but only move when the gain is real and stable."""

    def __init__(self, num_envs: int, num_regions: int, margin: float = SWITCH_MARGIN,
                 min_dwell: int = MIN_DWELL, device=None):
        if num_regions < 1:
            raise ValueError("need at least one region")
        self.margin = float(margin)
        self.min_dwell = int(min_dwell)
        self.index = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.dwell = torch.zeros(num_envs, dtype=torch.long, device=device)

    def step(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """scores # x ∈ ℝ^{n×r} -> (chosen index, switched mask)"""
        best_score, best_index = scores.max(dim=-1)
        current_score = scores.gather(1, self.index[:, None]).squeeze(1)
        gain = best_score - current_score
        self.dwell += 1
        switch = (best_index != self.index) & (gain > self.margin) & (self.dwell >= self.min_dwell)
        self.index = torch.where(switch, best_index, self.index)
        self.dwell = torch.where(switch, torch.zeros_like(self.dwell), self.dwell)
        return self.index, switch

    def reset(self, ids: torch.Tensor) -> None:
        self.index[ids] = 0
        self.dwell[ids] = 0
