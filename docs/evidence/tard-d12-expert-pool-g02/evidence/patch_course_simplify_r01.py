"""Add an opt-in course simplification to the isolated TARD workspace.

The human authorised reducing the two features that no trained policy could
clear: the three 0.29-0.30 m voids at B7-B9 and the 0.17 m riser at B11. The
deployed workspace keeps the original geometry; this patch only touches the
isolated copy and only when GO1_SIMPLIFY_COURSE=1.

Scales:
  GO1_SIMPLIFY_GAP_SCALE  default 0.55  -> 0.30 m void becomes ~0.165 m
  GO1_SIMPLIFY_HIGH_STEP  default 0.12  -> below the ~0.16 m static limit
"""

PATH = (
    "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
    "source/go1_hier_sim/go1_hier_sim/envs/geometry.py"
)

HELPER_ANCHOR = "GAP_JUMP_THRESHOLD_M = GAP_JUMP_WIDTH_M\n"
HELPER = HELPER_ANCHOR + '''

def _simplify_gap_scale() -> float:
    """Void-width multiplier for the authorised simplified course."""
    import os

    if os.environ.get("GO1_SIMPLIFY_COURSE") != "1":
        return 1.0
    return float(os.environ.get("GO1_SIMPLIFY_GAP_SCALE", "0.55"))


def _simplify_high_step() -> float:
    """Height of the single tall riser in the final staircase."""
    import os

    if os.environ.get("GO1_SIMPLIFY_COURSE") != "1":
        return 0.17
    return float(os.environ.get("GO1_SIMPLIFY_HIGH_STEP", "0.12"))
'''

WIDTH_ANCHOR = """            width = float(np.clip(base_width * (0.85 + 0.30 * progress), band_lo, band_hi))
"""
WIDTH_NEW = """            width = float(np.clip(base_width * (0.85 + 0.30 * progress), band_lo, band_hi))
            # Simplified course: shrink the void only, keeping the band floor so
            # narrow walking gaps stay narrow.
            width = float(np.clip(width * _simplify_gap_scale(), band_lo, band_hi))
"""

HIGH_ANCHOR = "high_step_rise=0.17 * high_scale)"
HIGH_NEW = "high_step_rise=_simplify_high_step() * high_scale)"

text = open(PATH, encoding="utf-8").read()

if "_simplify_gap_scale" in text:
    print("ALREADY_PATCHED")
else:
    for label, old, new in (
        ("helper", HELPER_ANCHOR, HELPER),
        ("gap width", WIDTH_ANCHOR, WIDTH_NEW),
        ("high step", HIGH_ANCHOR, HIGH_NEW),
    ):
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"anchor not unique for {label}: {count}")
        text = text.replace(old, new)
    with open(PATH, "w", encoding="utf-8") as handle:
        handle.write(text)
    print("PATCHED")

lines = open(PATH, encoding="utf-8").read().split("\n")
for index, line in enumerate(lines):
    if "_simplify_gap_scale()" in line or "_simplify_high_step() * high_scale" in line:
        print(f"{index + 1:6d} {line}")
print("SHOWN")
