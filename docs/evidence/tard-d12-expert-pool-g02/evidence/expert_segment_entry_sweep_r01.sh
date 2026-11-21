#!/usr/bin/env bash
# Measure each frozen expert from its own route-segment entry on the real course.
#
# Uses the deployed slice-spawn path: GO1_SLICE_TRAIN starts the episode at
# GO1_SLICE_SPAWN_X and counts success only when course x reaches
# GO1_SLICE_GOAL_X. Episodes equal environment count, so every environment
# contributes exactly one first episode and the spawn offset cannot accumulate.
set -Eeuo pipefail
umask 077
LIVE=/config/Desktop/sim
OUT="$LIVE/reports/diagnostics/student_full_course_rl_d12_r03_20261114"
EVAL="$OUT/diagnostics/tard_g02_segment_entry_a01"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ ! -e "$EVAL" ]] || { echo DIAGNOSTIC_OUTPUT_EXISTS; exit 75; }
[[ -z "$(ps -eo args | grep -E '[p]ython .*[/]scripts/sim.py|[p]ython .*tard_g0' || true)" ]] || { echo SIM_BUSY; exit 74; }
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F, '$1+0==0 {print $2+0}')
[[ -n "$GPU" && "$GPU" -le 256 ]] || { echo GPU_BUSY memory_mib="${GPU:-unknown}"; exit 74; }
mkdir -p "$EVAL/logs" "$EVAL/traces" "$EVAL/plans" "$EVAL/tmp"

/root/env_isaaclab/bin/python -B - "$EVAL/plans/course_16.json" <<'PY'
import json, sys
json.dump({
    "stage": 0, "temperature": 1.0, "target_level": 1,
    "allowed_speed_levels": [0, 1, 2, 3, 4],
    "families": ["combined"] * 16, "difficulty": [0.1] * 16,
    "speed_level": [0] * 16, "speed_min": 0.35, "speed_max": 0.8,
}, open(sys.argv[1], "w"), indent=1)
print("PLAN_WRITTEN")
PY

export DISPLAY=:1 __GLX_VENDOR_LIBRARY_NAME=nvidia CUDA_VISIBLE_DEVICES=0
export TMPDIR="$EVAL/tmp" PYTHONPATH="$OUT/workspace/source/go1_hier_sim"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ISAACLAB_PATH=/config/Desktop/IsaacLab VIRTUAL_ENV=/root/env_isaaclab
export LD_LIBRARY_PATH="$LIVE/.runtime-libs/nvidia/cudnn/lib"
export GO1_PPO_CONFIG_PATH="$OUT/workspace/configs/ppo.json"
export GO1_REWARD_CONFIG_PATH="$OUT/evidence/simple_reward.toml"
export GO1_POLICY_VARIANT=map_attn_v3 GO1_V8_TERRAIN_CONTROL=1
export GO1_FULL_RELAY_D10=0 GO1_D11_STUDENT_ONLY=0 GO1_D11_STRICT_FIRST=0 GO1_DDP_BACKEND=gloo
export GO1_V29_TEACHER_DISTILL=0 GO1_V19_PRELAUNCH_REWARD=0 GO1_V19_COMBINED=0
export GO1_A06_OBSERVATION_D08=0 GO1_V128_FILTER_OBS=0 GO1_MULTIRES_SCAN=0
export GO1_DR_MASS_UP=0.5 GO1_DR_PUSH_VEL=0 GO1_DR_MOTOR_PCT=0.02 GO1_DR_COM_SCALE=0.25
export GO1_DR_FRICTION_STATIC_MIN=0.5 GO1_DR_FRICTION_STATIC_MAX=1.3 GO1_DR_FRICTION_DYNAMIC_MIN=0.4 GO1_DR_FRICTION_DYNAMIC_MAX=1.1
export GO1_OBS_DELAY_STEPS=0 GO1_OBS_DELAY_RANDOM=0 GO1_OBS_NOISE_STD=0 GO1_OBS_BIAS_RAD=0 GO1_OBS_SCAN_DROPOUT=0

run_segment() {
  local name="$1" spawn="$2" goal="$3" ckpt="$4"
  echo "=== SEGMENT_START $name spawn=$spawn goal=$goal"
  sha256sum "$ckpt"
  GO1_TASK_PLAN="$EVAL/plans/course_16.json" \
  GO1_SLICE_TRAIN=1 GO1_SLICE_SPAWN_X="$spawn" GO1_SLICE_GOAL_X="$goal" \
  GO1_RUN_ID="tard-g02-seg-$name-a01" \
  /config/Desktop/IsaacLab/isaaclab.sh -p "$LIVE/scripts/sim.py" evaluate \
    --stage stage1 --terrain lp_acrl --headless --device cuda:0 \
    --num-envs 16 --episodes 16 --episode-seconds 120 \
    --seed 20261117 \
    --checkpoint "$ckpt" \
    --episode-trace "$EVAL/traces/$name.jsonl" \
    --run-name "tard-g02-seg-$name-a01" \
    --kit_args="--/log/file=$EVAL/logs/$name.kit.log" \
    > "$EVAL/logs/$name.log" 2>&1
  echo "=== SEGMENT_EXIT $name rc=$?"
}

run_segment entrance   0.30  3.65  /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_entrance-s01-p1-d1/model_299.pt
run_segment tire_b3    3.90  6.63  /config/Desktop/sim/checkpoints/stage1/2026-10-16_go1-v15-tire-teacher-s01-p1-d1/model_899.pt
run_segment slopes     6.90  11.63 /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_slopes-s01-p1-d1/model_299.pt
run_segment midstairs  11.90 15.02 /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_midstairs-s01-p1-d1/model_299.pt
run_segment junction   15.20 17.76 /config/Desktop/sim/checkpoints/stage1/2026-10-19_go1-v116-junction-s01-p1-d1/model_299.pt
run_segment long       16.10 20.66 /config/Desktop/sim/checkpoints/stage1/2026-10-17_15-32-19_2026-10-17_go1-v19p4-long-teacher-s01-p1-d1/model_899.pt
run_segment highstairs 23.90 30.28 /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_highstairs-s01-p1-d1/model_299.pt
run_segment tire_b12   30.50 33.88 /config/Desktop/sim/checkpoints/stage1/2026-10-16_go1-v15-tire-teacher-s01-p1-d1/model_899.pt
echo "=== SEGMENT_SWEEP_DONE"
