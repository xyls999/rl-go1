"""Generate a per-segment reward config whose finish fires at the segment exit.

The deployed simple_reward.toml places goal_reached at the course finish
(33.1), so a segment run never rewarded crossing its own exit. This writes one
copy per segment with goal_reached start_offset/end_offset at the segment goal
and prints the edited block for review.
"""

import re
import sys

SOURCE = (
    "/config/Desktop/sim/reports/diagnostics/student_full_course_rl_d12_r03_20261114/"
    "evidence/simple_reward.toml"
)
OUT_DIR = "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/configs"

SEGMENTS = {
    "entrance": 3.65,
    "tire_b3": 6.63,
    "slopes": 11.63,
    "midstairs": 15.02,
    "junction": 17.76,
    "long": 20.66,
    "highstairs": 30.28,
    "tire_b12": 33.88,
}

text = open(SOURCE, encoding="utf-8").read()
for name, goal in SEGMENTS.items():
    start = goal
    end = goal + 1.0
    patched = re.sub(
        r"(\[goal_reached\]\nweight = [0-9.]+\n)start_offset = [0-9.]+\nend_offset = [0-9.]+\n",
        lambda m: f"{m.group(1)}start_offset = {start:.2f}\nend_offset = {end:.2f}\n",
        text,
        count=1,
    )
    if patched == text:
        raise SystemExit(f"goal_reached block not found for {name}")
    path = f"{OUT_DIR}/segment_reward_{name}.toml"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(patched)
    block = [line for line in patched.split("\n") if "offset" in line]
    print(f"{name}: {path} {block}")

print("SEGMENT_REWARDS_DONE")
