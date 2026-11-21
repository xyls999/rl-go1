"""Fix the simplification clip: the band floor kept the void at 0.29 m.

The first patch scaled the width and then clipped it to [band_lo, band_hi],
where band_lo for the long gaps is GAP_LONG_WIDTH_MIN (0.29). The scale was
therefore erased. Clip to the scaled value as the new floor instead.
"""

PATH = (
    "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
    "source/go1_hier_sim/go1_hier_sim/envs/geometry.py"
)

OLD = """            # Simplified course: shrink the void only, keeping the band floor so
            # narrow walking gaps stay narrow.
            width = float(np.clip(width * _simplify_gap_scale(), band_lo, band_hi))
"""

NEW = """            # Simplified course: shrink the void. The band floor must not undo
            # the scale: the long-gap band starts at GAP_LONG_WIDTH_MIN (0.29),
            # so clipping to it would erase the reduction.
            scale = _simplify_gap_scale()
            if scale != 1.0:
                scaled = width * scale
                width = float(np.clip(scaled, min(band_lo, scaled), band_hi))
"""

text = open(PATH, encoding="utf-8").read()
if NEW in text:
    print("ALREADY_FIXED")
else:
    count = text.count(OLD)
    if count != 1:
        raise SystemExit(f"anchor not unique: {count}")
    open(PATH, "w", encoding="utf-8").write(text.replace(OLD, NEW))
    print("FIXED")

lines = open(PATH, encoding="utf-8").read().split("\n")
for index, line in enumerate(lines):
    if "min(band_lo, scaled)" in line:
        for offset in range(index - 6, index + 2):
            print(f"{offset + 1:6d} {lines[offset]}")
print("SHOWN")
