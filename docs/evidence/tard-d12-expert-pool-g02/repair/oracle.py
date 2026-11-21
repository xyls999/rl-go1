"""Stage-2 oracle: assemble observation repair, action repair, representation.

The oracle is the only component allowed to read privileged terrain truth, and
only at training time. It returns the teacher action, the repaired observation
that produced it, and the shared physical-semantics vector that stage 3 aligns
against.

It never silently pretends: if the short-horizon predictor has not been fitted,
`action_repair_active` is False and the oracle falls back to single-teacher
forwarding, which the caller can log.
"""

from __future__ import annotations

import torch

try:  # package import (inside go1_hier_sim.repair)
    from .action_repair import (ShortHorizonPredictor, build_candidates,
                                score_candidates, select, shared_representation)
    from .mask import apply_mask_with_confidence, build_mask, relief_coords
    from .router import HysteresisRouter, predict_footfalls, region_scores
    from .selector import LearnedSelector, candidate_features
except ImportError:  # flat import (scripts and tests in this directory)
    from action_repair import (ShortHorizonPredictor, build_candidates,
                               score_candidates, select, shared_representation)
    from mask import apply_mask_with_confidence, build_mask, relief_coords
    from router import HysteresisRouter, predict_footfalls, region_scores
    from selector import LearnedSelector, candidate_features


TOP_K = 2


class TeacherRepairOracle:
    """Route → mask → candidate actions → prediction → selection."""

    def __init__(self, regions: torch.Tensor, num_envs: int, radius: float = 0.18,
                 margin: float = 0.05, min_dwell: int = 3, device=None):
        if regions.dim() != 2 or regions.shape[-1] != 2:
            raise ValueError("regions must be [r,2] trainer course bounds")
        self.regions = regions
        self.radius = float(radius)
        self.router = HysteresisRouter(num_envs, regions.shape[0], margin=margin,
                                       min_dwell=min_dwell, device=device)
        self.predictor = ShortHorizonPredictor()
        self.selector = None
        self.device = device

    def load_selector(self, path) -> None:
        import torch as _torch
        state = _torch.load(path, map_location="cpu")
        model = LearnedSelector()
        model.load_state_dict(state["model"])
        model.to(self.device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.selector = model

    @property
    def action_repair_active(self) -> bool:
        return bool(self.predictor.fitted.item())

    def repair_observation(self, values: torch.Tensor, confidence: torch.Tensor,
                           cell_course_x: torch.Tensor, foot_xy: torch.Tensor,
                           contact: torch.Tensor, foot_z: torch.Tensor,
                           velocity_xy: torch.Tensor, hip_xy: torch.Tensor,
                           swing_time_left: torch.Tensor, stance_time: torch.Tensor,
                           forward_axis: torch.Tensor):
        """Return (repaired values, repaired confidence, info dict)."""
        landing = predict_footfalls(foot_xy, contact.to(foot_xy.dtype) > 0.5,
                                    velocity_xy, hip_xy, swing_time_left, stance_time)
        scores = region_scores(landing, self.regions, forward_axis)
        index, switched = self.router.step(scores)
        active = self.regions[index]
        cells = relief_coords(device=values.device)
        mask = build_mask(cell_course_x, cells, foot_xy, landing, active, self.radius)
        repaired, repaired_confidence = apply_mask_with_confidence(values, confidence, mask)
        info = {"route_index": index, "switched": switched, "scores": scores,
                "mask": mask, "landing": landing}
        return repaired, repaired_confidence, info

    def choose_action(self, expert_actions: torch.Tensor, scores: torch.Tensor,
                      state: torch.Tensor, previous_action: torch.Tensor,
                      contact: torch.Tensor, landing_xy: torch.Tensor,
                      foot_z: torch.Tensor, support_margin: torch.Tensor,
                      hazard: torch.Tensor | None = None,
                      owner: torch.Tensor | None = None,
                      blend_owner: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, dict]:
        """Strict ownership: only the owner expert may act.

        When `owner` is given the candidate set is restricted to that expert; a
        limb-wise blend with `blend_owner` is allowed only during the short
        hand-over window, so experts never mix outside their own terrain.
        """
        """expert_actions # x ∈ ℝ^{n×k×12}, scores # x ∈ ℝ^{n×r} (route scores)."""
        if expert_actions.dim() != 3 or expert_actions.shape[-1] != 12:
            raise ValueError("expert_actions must be [n,k,12]")
        if scores.dim() != 2 or scores.shape[0] != expert_actions.shape[0]:
            raise ValueError("scores must be [n,r]")
        if owner is not None:
            owner = owner.to(expert_actions.device).long()
            picked = owner[:, None].expand(-1, 1)
            if blend_owner is not None:
                picked = torch.cat((picked, blend_owner.to(expert_actions.device).long()[:, None]), dim=1)
            gathered = expert_actions.gather(
                1, picked[:, :, None].expand(-1, -1, expert_actions.shape[-1]))
            candidates, labels = build_candidates(gathered)
            if gathered.shape[1] == 1:
                candidates = gathered                      # owner only
                labels = ["owner"]
        else:
            k = min(TOP_K, expert_actions.shape[1])
            top = torch.topk(scores, k=k, dim=-1).indices
            # gather along the EXPERT axis (dim=1); dim=2 would permute action
            # components inside each expert instead of selecting an expert.
            gathered = expert_actions.gather(
                1, top[:, :, None].expand(-1, -1, expert_actions.shape[-1]))
            candidates, labels = build_candidates(gathered)

        info = {"candidates": candidates.shape[1], "labels": labels,
                "action_repair_active": self.action_repair_active,
                "selector_active": self.selector is not None}
        if self.action_repair_active:
            with torch.no_grad():
                predicted = torch.stack([self.predictor.rollout(state, candidates[:, i])
                                         for i in range(candidates.shape[1])], dim=1)
            if self.selector is not None:
                feats = candidate_features(state, candidates, predicted, hazard)
                candidate_scores = self.selector(feats)
            else:
                candidate_scores = score_candidates(predicted, candidates,
                                                    previous_action, hazard=hazard)
            action, chosen = select(candidates, candidate_scores)
            info.update({"scores": candidate_scores, "chosen": chosen,
                         "predicted": predicted})
        else:
            action = candidates[:, 0]
            info["chosen"] = torch.zeros(action.shape[0], dtype=torch.long)

        info["shared"] = shared_representation(contact, landing_xy, foot_z,
                                               support_margin, scores)
        return action, info
