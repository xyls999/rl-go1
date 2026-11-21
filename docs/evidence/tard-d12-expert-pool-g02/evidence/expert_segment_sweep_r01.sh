#!/usr/bin/env bash
# Measure each frozen TARD-D12 expert on the unchanged full course.
# Read-only with respect to the course and the expert weights; every run writes
# only inside its own new evidence directory.
set -Eeuo pipefail
umask 077
LIVE=/config/Desktop/sim
OUT="$LIVE/reports/diagnostics/student_full_course_rl_d12_r03_20261114"
EVAL="$OUT/diagnostics/tard_g02_expert_segment_a04"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ ! -e "$EVAL" ]] || { echo DIAGNOSTIC_OUTPUT_EXISTS; exit 75; }
[[ -z "$(ps -eo args | grep -E '[p]ython .*[/]scripts/sim.py|[p]ython .*tard_g0' || true)" ]] || { echo SIM_BUSY; exit 74; }
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F, '$1+0==0 {print $2+0}')
[[ -n "$GPU" && "$GPU" -le 256 ]] || { echo GPU_BUSY memory_mib="${GPU:-unknown}"; exit 74; }
mkdir -p "$EVAL/reports" "$EVAL/tmp" "$EVAL/logs" "$EVAL/traces"
/root/env_isaaclab/bin/python -B - "$EVAL/task_plan_32.json" <<'PY'
import json, sys
plan = {
    "stage": 0,
    "temperature": 1.0,
    "target_level": 1,
    "allowed_speed_levels": [0, 1, 2, 3, 4],
    "families": ["combined"] * 32,
    "difficulty": [0.1] * 32,
    "speed_level": [0] * 32,
    "speed_min": 0.35,
    "speed_max": 0.8,
}
json.dump(plan, open(sys.argv[1], "w"), indent=1)
print("PLAN_WRITTEN", sys.argv[1], len(plan["families"]))
PY
export DISPLAY=:1 __GLX_VENDOR_LIBRARY_NAME=nvidia CUDA_VISIBLE_DEVICES=0
export TMPDIR="$EVAL/tmp" PYTHONPATH="$OUT/workspace/source/go1_hier_sim"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ISAACLAB_PATH=/config/Desktop/IsaacLab VIRTUAL_ENV=/root/env_isaaclab
export LD_LIBRARY_PATH="$LIVE/.runtime-libs/nvidia/cudnn/lib"
export GO1_PPO_CONFIG_PATH="$OUT/workspace/configs/ppo.json"
export GO1_REWARD_CONFIG_PATH="$OUT/evidence/simple_reward.toml"
export GO1_TASK_PLAN="$EVAL/task_plan_32.json"
export GO1_POLICY_VARIANT=map_attn_v3 GO1_V8_TERRAIN_CONTROL=1
export GO1_FULL_RELAY_D10=0 GO1_D11_STUDENT_ONLY=0 GO1_D11_STRICT_FIRST=0 GO1_DDP_BACKEND=gloo
export GO1_V29_TEACHER_DISTILL=0 GO1_V19_PRELAUNCH_REWARD=0 GO1_V19_COMBINED=0
export GO1_A06_OBSERVATION_D08=0 GO1_V128_FILTER_OBS=0 GO1_MULTIRES_SCAN=0 GO1_SLICE_TRAIN=0
export GO1_DR_MASS_UP=0.5 GO1_DR_PUSH_VEL=0 GO1_DR_MOTOR_PCT=0.02 GO1_DR_COM_SCALE=0.25
export GO1_DR_FRICTION_STATIC_MIN=0.5 GO1_DR_FRICTION_STATIC_MAX=1.3 GO1_DR_FRICTION_DYNAMIC_MIN=0.4 GO1_DR_FRICTION_DYNAMIC_MAX=1.1
export GO1_OBS_DELAY_STEPS=0 GO1_OBS_DELAY_RANDOM=0 GO1_OBS_NOISE_STD=0 GO1_OBS_BIAS_RAD=0 GO1_OBS_SCAN_DROPOUT=0

run_one() {
  local name="$1" ckpt="$2"
  echo "=== EXPERT_START $name $ckpt"
  sha256sum "$ckpt"
  GO1_RUN_ID="tard-g02-expert-$name-a01" \
  /config/Desktop/IsaacLab/isaaclab.sh -p "$LIVE/scripts/sim.py" evaluate \
    --stage stage1 --terrain lp_acrl --headless --device cuda:0 \
    --num-envs 32 --episodes 32 --episode-seconds 120 \
    --seed 20261117 \
    --checkpoint "$ckpt" \
    --episode-trace "$EVAL/traces/$name.jsonl" \
    --run-name "tard-g02-expert-$name-a01" \
    --kit_args="--/log/file=$EVAL/logs/$name.kit.log" \
    > "$EVAL/logs/$name.log" 2>&1
  echo "=== EXPERT_EXIT $name rc=$?"
}

run_one entrance   /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_entrance-s01-p1-d1/model_299.pt
run_one tire       /config/Desktop/sim/checkpoints/stage1/2026-10-16_go1-v15-tire-teacher-s01-p1-d1/model_899.pt
run_one slopes     /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_slopes-s01-p1-d1/model_299.pt
run_one midstairs  /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_midstairs-s01-p1-d1/model_299.pt
run_one junction   /config/Desktop/sim/checkpoints/stage1/2026-10-19_go1-v116-junction-s01-p1-d1/model_299.pt
run_one long       /config/Desktop/sim/checkpoints/stage1/2026-10-17_15-32-19_2026-10-17_go1-v19p4-long-teacher-s01-p1-d1/model_899.pt
run_one highstairs /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_highstairs-s01-p1-d1/model_299.pt
run_one general    /config/Desktop/sim/checkpoints/stage1/2026-10-18_go1-v26-triple-refine-s01-p1-d1/model_899.pt
echo "=== EXPERT_SWEEP_DONE"
ls -1 "$EVAL/reports"
