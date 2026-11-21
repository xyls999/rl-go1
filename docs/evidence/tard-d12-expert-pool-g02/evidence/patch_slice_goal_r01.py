"""Add the slice-goal override to the locomotion-stage success branch.

The deployed runtime applies `GO1_SLICE_GOAL_X` only inside the navigation
branch, so a stage1 (locomotion) evaluation keeps using the reward config's
course finish offset (33.1) and cannot accept a segment exit. This patch adds
the same override to the locomotion branch and verifies the edited region.
"""

PATH = (
    "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
    "source/go1_hier_sim/go1_hier_sim/envs/runtime.py"
)

OLD = """            distance = rectangular_region_distance(
                forward, lateral, goal["start_offset"], goal["end_offset"], goal["half_width"]
            )
            reached = distance == 0.0
"""

NEW = """            distance = rectangular_region_distance(
                forward, lateral, goal["start_offset"], goal["end_offset"], goal["half_width"]
            )
            reached = distance == 0.0
            if self._slice_spawn > 0.0:
                # Segment acceptance for a locomotion-stage run. The navigation
                # branch already had this override; without it a slice run is
                # judged by the reward config's course finish instead of the
                # segment exit.
                reached = local[:, 0] >= self._slice_goal
"""

with open(PATH, encoding="utf-8") as handle:
    text = handle.read()

if NEW.split("\n")[5] in text:
    print("ALREADY_PATCHED")
else:
    count = text.count(OLD)
    if count != 1:
        raise SystemExit(f"anchor not unique: {count}")
    text = text.replace(OLD, NEW)
    with open(PATH, "w", encoding="utf-8") as handle:
        handle.write(text)
    print("PATCHED")

lines = open(PATH, encoding="utf-8").read().split("\n")
for index, line in enumerate(lines):
    if "Segment acceptance for a locomotion-stage run" in line:
        for offset in range(index - 6, index + 8):
            print(f"{offset + 1:6d} {lines[offset]}")
print("SHOWN")
