"""Generate four independent expert-retraining packs on the Desktop.

Each pack targets one weak segment, carries its own shaped reward file, and
runs on its own GPU from the teacher checkpoint that currently covers that
segment. Nothing here touches the simulator; it only writes source files.
"""

import os
import re

ROOT = r"C:\Users\Administrator\Desktop\TARD_Experts"
BASE = r"E:\tmp-issac\docs\evidence\d12-r03-full-course-dev-r03\evidence\simple_reward.toml"

WS = "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace"
CK = "/config/Desktop/sim/checkpoints/stage1"

PACKS = {
    "entrance_gaps": {
        "segment": "B0-B2 three small gaps (0.082 m each)",
        "spawn": 0.30,
        "goal": 3.645,
        "init": f"{CK}/2026-10-27_go1-v110t-combined_part_entrance-s01-p1-d1/model_299.pt",
        "baseline": "0.625 (20/32)",
        "shape": {
            "supported_short": 2.0,
            "safe_segment": 1.0,
            "no_progress": -0.6,
            "forward_progress": 5.0,
            "goal_reached": 200.0,
        },
        "why": "Three consecutive 8 cm gaps: pay for supported short crossings and for finishing the segment, punish standing still.",
    },
    "mid_stairs": {
        "segment": "B6 three-rise staircase",
        "spawn": 11.75,
        "goal": 15.020,
        "init": f"{CK}/2026-10-27_go1-v110t-combined_part_midstairs-s01-p1-d1/model_299.pt",
        "baseline": "0.500 (16/32)",
        "shape": {
            "phase_clearance": 0.8,
            "base_height": 1.0,
            "feet_slide": -0.3,
            "no_progress": -0.6,
            "goal_reached": 200.0,
        },
        "why": "Failures sit mid-staircase: pay for foot clearance and body height, punish growing stall time.",
    },
    "long_gaps": {
        "segment": "B7-B9 three voids (0.16 m each)",
        "spawn": 15.85,
        "goal": 20.258,
        "init": f"{CK}/go1-v1333-longgap-simple-reward-warmstart900-a06-r03/model_899.pt",
        "baseline": "0 (1/46 crossed two voids, none crossed the third)",
        "shape": {
            "leap_clear": 2.5,
            "gap_intrusion": -0.8,
            "no_progress": -0.6,
            "forward_progress": 5.0,
            "goal_reached": 200.0,
        },
        "why": "Only a real four-foot flight clears a void: pay the leap once, charge entering the trench, punish stalling.",
    },
    "high_stairs": {
        "segment": "B11 eight-rise staircase",
        "spawn": 23.30,
        "goal": 29.878,
        "init": f"{CK}/2026-10-27_go1-v110t-combined_part_highstairs-s01-p1-d1/model_299.pt",
        "baseline": "0.000 (0/24, five candidates all zero)",
        "shape": {
            "phase_clearance": 1.0,
            "base_height": 1.2,
            "foot_load_balance": -0.15,
            "feet_slide": -0.3,
            "no_progress": -0.6,
            "goal_reached": 200.0,
        },
        "why": "Eight rises need repeated clearance and load balance: pay clearance and posture, keep height, punish stalling.",
    },
}

REWARD_HEADER = """# {title} reward shaping - copy of the D12 stage-1 contract with the
# finish moved to the segment exit and the listed terms switched on.
# Baseline before this run: {baseline}
# Rationale: {why}
"""


def set_weight(text, section, value):
    pattern = rf"(\[{section}\][^\[]*?weight = )-?[0-9.]+"
    new, count = re.subn(pattern, lambda m: f"{m.group(1)}{value}", text, count=1)
    if count != 0:
        return new
    raise SystemExit(f"section {section} not found")


base = open(BASE, encoding="utf-8").read()

for name, cfg in PACKS.items():
    folder = os.path.join(ROOT, name)
    os.makedirs(folder, exist_ok=True)

    # goal -> segment exit
    shaped = re.sub(
        r"(\[goal_reached\]\nweight = [0-9.]+\n)start_offset = [0-9.]+\nend_offset = [0-9.]+\n",
        lambda m: f"{m.group(1)}start_offset = {cfg['goal']:.3f}\nend_offset = {cfg['goal'] + 1.0:.3f}\n",
        base,
        count=1,
    )
    for section, value in cfg["shape"].items():
        shaped = set_weight(shaped, section, value)

    header = REWARD_HEADER.format(
        title=name, baseline=cfg["baseline"], why=cfg["why"]
    )
    with open(os.path.join(folder, "rewards.toml"), "w", encoding="utf-8") as fh:
        fh.write(header + shaped)

    train = f"""#!/usr/bin/env bash
# {name}: one GPU, warm start from the existing teacher, own shaped reward.
# Segment: {cfg['segment']}
# Spawn {cfg['spawn']} m -> goal {cfg['goal']} m on the unchanged course.
set -Eeuo pipefail
GPU=${{1:?gpu index}}
ITERS=${{2:-1200}}
WS={WS}
LIVE=/config/Desktop/sim
RUN_ID=tard-expert-{name}
export CUDA_VISIBLE_DEVICES="$GPU"
export DISPLAY=:1 __GLX_VENDOR_LIBRARY_NAME=nvidia
export TMPDIR="$WS/reports/{name}/tmp" PYTHONPATH="$WS/source/go1_hier_sim"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ISAACLAB_PATH=/config/Desktop/IsaacLab VIRTUAL_ENV=/root/env_isaaclab
export LD_LIBRARY_PATH="$LIVE/.runtime-libs/nvidia/cudnn/lib"
export GO1_PPO_CONFIG_PATH="$WS/configs/ppo.json"
export GO1_REWARD_CONFIG_PATH="$WS/configs/{name}_rewards.toml"
export GO1_TASK_PLAN="$WS/reports/{name}/plans/course_128.json"
export GO1_SIMPLIFY_COURSE=1
export GO1_POLICY_VARIANT=map_attn_v3 GO1_V8_TERRAIN_CONTROL=1
export GO1_FULL_RELAY_D10=0 GO1_V29_TEACHER_DISTILL=0 GO1_DDP_BACKEND=gloo
export GO1_SLICE_TRAIN=1 GO1_SLICE_SPAWN_X={cfg['spawn']} GO1_SLICE_GOAL_X={cfg['goal']}
export GO1_ENTRY_VX_MIN=0.35 GO1_ENTRY_VX_MAX=0.80 GO1_ENTRY_YAW_RAD=0.05
export GO1_FALL_RELATIVE=1 GO1_V19_PRELAUNCH_REWARD=0 GO1_V19_COMBINED=0
export GO1_A06_OBSERVATION_D08=0 GO1_V128_FILTER_OBS=0 GO1_MULTIRES_SCAN=0
export GO1_DR_MASS_UP=0.5 GO1_DR_PUSH_VEL=0 GO1_DR_MOTOR_PCT=0.02 GO1_DR_COM_SCALE=0.25
export GO1_DR_FRICTION_STATIC_MIN=0.5 GO1_DR_FRICTION_STATIC_MAX=1.3
export GO1_DR_FRICTION_DYNAMIC_MIN=0.4 GO1_DR_FRICTION_DYNAMIC_MAX=1.1
export GO1_OBS_DELAY_STEPS=0 GO1_OBS_DELAY_RANDOM=0 GO1_OBS_NOISE_STD=0
export GO1_OBS_BIAS_RAD=0 GO1_OBS_SCAN_DROPOUT=0
mkdir -p "$TMPDIR" "$WS/reports/{name}/plans"
/root/env_isaaclab/bin/python -B - "$GO1_TASK_PLAN" <<'PY'
import json, sys
json.dump({{"stage": 0, "temperature": 1.0, "target_level": 1,
          "allowed_speed_levels": [0, 1, 2, 3, 4],
          "families": ["combined"] * 128, "difficulty": [0.1] * 128,
          "speed_level": [0] * 128, "speed_min": 0.35, "speed_max": 0.8}},
         open(sys.argv[1], "w"), indent=1)
PY
exec /config/Desktop/IsaacLab/isaaclab.sh -p "$LIVE/scripts/sim.py" train --stage stage1 \\
  --terrain lp_acrl --headless --device cuda:0 \\
  --num-envs 128 --iterations "$ITERS" --episode-seconds 90 \\
  --speed-min 0.35 --speed-max 0.8 --seed 20261130 \\
  --initialize-from {cfg['init']} \\
  --run-name "$RUN_ID" --kit_args="--/log/file=$TMPDIR/kit.log"
"""
    with open(os.path.join(folder, "train.sh"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(train)

    readme = f"""# {name}

目标路段：{cfg['segment']}
出生 {cfg['spawn']} m → 终点 {cfg['goal']} m（不改赛道，仅用段口出生与段口判定）
热启动：`{cfg['init']}`
现有教师在该段的完成率：{cfg['baseline']}
塑形理由：{cfg['why']}

## 文件

- `rewards.toml` —— 这份奖励的完整内容（基于 D12 阶段一契约，只改终点与下列权重）
- `train.sh` —— 单卡训练脚本：`bash train.sh <gpu> [iterations]`

## 本次启用的权重

| 项 | 权重 |
|---|---|
""" + "\n".join(f"| `{k}` | {v} |" for k, v in cfg["shape"].items()) + f"""

## 运行

```bash
bash train.sh 0 1200     # 0 号卡，1200 迭代
```

## 验收

训练结束后用同一段的段口评估（spawn {cfg['spawn']} → goal {cfg['goal']}），
只把「越过段口」计为成功，跌倒/掉沟/超时全部单列。
"""
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme)

    print(f"WROTE {folder}")
print("done")
