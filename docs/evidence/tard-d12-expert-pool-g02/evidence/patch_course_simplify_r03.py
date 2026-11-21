"""Restrict the course simplification to the long jump gaps only.

Scaling every void shrank the entrance gaps from 0.080 m to 0.045 m, which
broke the start segment: the evaluated expert's median terminal position fell
from 13.9 m to 1.4 m, i.e. it now fails at the first entrance gap. Only the
three 0.29-0.30 m voids are authorised for simplification.
"""

PATH = (
    "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
    "source/go1_hier_sim/go1_hier_sim/envs/geometry.py"
)

OLD = """            scale = _simplify_gap_scale()
            if scale != 1.0:
                scaled = width * scale
                width = float(np.clip(scaled, min(band_lo, scaled), band_hi))
"""

NEW = """            scale = _simplify_gap_scale()
            if scale != 1.0 and width > GAP_JUMP_THRESHOLD_M:
                # Only the long voids are authorised for simplification; the
                # entrance gaps must keep their trained width, otherwise the
                # start segment degrades.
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
    if "Only the long voids are authorised" in line:
        for offset in range(index - 3, index + 6):
            print(f"{offset + 1:6d} {lines[offset]}")
print("SHOWN")
