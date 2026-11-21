"""Observation repair: contact-preserving terrain mask.

Layer: input. Masking the far, foreign terrain removes the observation shift the
expert was never trained on. Masking everything outside the active region would
also erase the ground the rear feet still stand on, so the feet and their
predicted landings are always kept, and the removed cells are replaced by a
smooth reference surface instead of zeros.
"""

from __future__ import annotations

import torch


CONTACT_RADIUS_M = 0.18
RELIEF_ROWS = 16
RELIEF_COLS = 32


def relief_coords(rows: int = RELIEF_ROWS, cols: int = RELIEF_COLS,
                  forward_m: float = 3.0, lateral_m: float = 2.4,
                  origin_x: float = 0.6, device=None):
    """Cell centres of the terrain relief grid in the body frame.

    returns # x ∈ ℝ^{rows*cols×2}, ordered row-major
    """
    fx = torch.linspace(origin_x, origin_x + forward_m, rows, device=device)
    ly = torch.linspace(-lateral_m, lateral_m, cols, device=device)
    grid = torch.stack(torch.meshgrid(fx, ly, indexing="ij"), dim=-1)
    return grid.reshape(-1, 2)


def contact_keep(cell_xy: torch.Tensor, foot_xy: torch.Tensor,
                 landing_xy: torch.Tensor, radius: float = CONTACT_RADIUS_M) -> torch.Tensor:
    """Cells inside `radius` of any foot or predicted landing.

    cell_xy    # x ∈ ℝ^{m×2}
    foot_xy    # x ∈ ℝ^{n×4×2}
    landing_xy # x ∈ ℝ^{n×4×2}
    returns    # x ∈ ℝ^{n×m} bool
    """
    if cell_xy.dim() != 2 or cell_xy.shape[-1] != 2:
        raise ValueError("cell_xy must be [m,2]")
    if foot_xy.shape != landing_xy.shape or foot_xy.dim() != 3 or foot_xy.shape[-1] != 2:
        raise ValueError("foot_xy and landing_xy must both be [n,4,2]")

    def near(points):
        delta = cell_xy[None, :, None, :] - points[:, None, :, :]   # x ∈ ℝ^{n×m×4×2}
        return (delta.square().sum(-1) <= radius * radius).any(-1)

    return near(foot_xy) | near(landing_xy)


def region_keep(cell_course_x: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Cells whose course coordinate falls inside the active region.

    cell_course_x # x ∈ ℝ^{n×m}
    region        # x ∈ ℝ^{n×2} [start, end)
    returns       # x ∈ ℝ^{n×m} bool
    """
    if cell_course_x.dim() != 2:
        raise ValueError("cell_course_x must be [n,m]")
    if region.shape != (cell_course_x.shape[0], 2):
        raise ValueError("region must be [n,2]")
    return (cell_course_x >= region[:, :1]) & (cell_course_x < region[:, 1:])


def build_mask(cell_course_x: torch.Tensor, cell_xy: torch.Tensor,
               foot_xy: torch.Tensor, landing_xy: torch.Tensor,
               region: torch.Tensor, radius: float = CONTACT_RADIUS_M) -> torch.Tensor:
    """M = max(M_region, M_contact) as a float mask.

    returns # x ∈ ℝ^{n×m}
    """
    keep = region_keep(cell_course_x, region) | contact_keep(cell_xy, foot_xy, landing_xy, radius)
    return keep.to(cell_course_x.dtype)


def apply_mask(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Keep masked cells, replace the rest with the masked median surface.

    values # x ∈ ℝ^{n×m}  measured heights
    mask   # x ∈ ℝ^{n×m}  1 = keep
    returns# x ∈ ℝ^{n×m}  repaired heights
    """
    if values.shape != mask.shape:
        raise ValueError("values and mask must share a shape")
    kept = torch.where(mask > 0, values, torch.full_like(values, float("nan")))
    reference = torch.nanmedian(kept, dim=-1, keepdim=True).values
    reference = torch.where(torch.isfinite(reference), reference,
                            torch.nan_to_num(values).median())
    return torch.where(mask > 0, values, reference)


def apply_mask_with_confidence(values: torch.Tensor, confidence: torch.Tensor,
                               mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Repair heights and drop confidence on cells that are not real observations."""
    repaired = apply_mask(values, mask)
    valid = (confidence > 0.5) & (mask > 0)
    return repaired, confidence * valid.to(confidence.dtype)
