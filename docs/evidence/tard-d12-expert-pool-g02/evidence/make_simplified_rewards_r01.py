"""Write per-segment reward configs for the simplified course.

Goals come from the locked simplified-geometry probe (course-local block ends),
not from the original course: the shortened voids shift every later feature.
"""

import re

SOURCE = (
    "/config/Desktop/sim/reports/diagnostics/student_full_course_rl_d12_r03_20261114/"
    "evidence/simple_reward.toml"
)
OUT_DIR = "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/configs"

# course-local block ends measured from the simplified route probe
GOALS = {
    "entrance": 3.645,
    "tire_b3": 6.625,
    "slopes": 11.628,
    "midstairs": 15.020,
    "junction": 17.631,
    "long": 20.258,
    "highstairs": 29.878,
    "tire_b12": 34.098,
}

text = open(SOURCE, encoding="utf-8").read()


def set_goal(text, goal):
    return re.sub(
        r"(\[goal_reached\]\nweight = [0-9.]+\n)start_offset = [0-9.]+\nend_offset = [0-9.]+\n",
        lambda m: f"{m.group(1)}start_offset = {goal:.3f}\nend_offset = {goal + 1.0:.3f}\n",
        text,
        count=1,
    )


for name, goal in GOALS.items():
    patched = set_goal(text, goal)
    if patched == text:
        raise SystemExit(f"goal_reached block not found for {name}")
    path = f"{OUT_DIR}/segment_reward_{name}.toml"
    open(path, "w", encoding="utf-8").write(patched)
    offsets = [line for line in patched.split("\n") if "offset" in line][:2]
    print(f"{name}: goal={goal} {offsets}")

# jump variant with the leap payoff enabled (penalty stays nonpositive)
jump = set_goal(text, GOALS["long"])
jump = re.sub(r"(\[leap_clear\][^\[]*?weight = )[0-9.]+",
              lambda m: f"{m.group(1)}1.5", jump, count=1)
jump = re.sub(r"(\[gap_intrusion\][^\[]*?weight = )[0-9.]+",
              lambda m: f"{m.group(1)}-0.5", jump, count=1)
open(f"{OUT_DIR}/segment_reward_jumps.toml", "w", encoding="utf-8").write(jump)
print("jumps: goal", GOALS["long"], "leap 1.5, gap_intrusion -0.5")

# full-course finish on the simplified layout: last block ends 34.098, so the
# finish strip starts at 34.598
finish = set_goal(text, 34.598)
open(f"{OUT_DIR}/segment_reward_finish.toml", "w", encoding="utf-8").write(finish)
print("finish: goal 34.598")

print("SIMPLIFIED_REWARDS_DONE")
