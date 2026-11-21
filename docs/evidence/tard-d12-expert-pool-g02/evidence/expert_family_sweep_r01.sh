#!/usr/bin/env bash
# Measure each frozen expert on its own route-segment terrain family.
#
# The earlier full-course sweep showed every specialist dying in the entrance
# small-gap trio (median course x ~3.2 m) before reaching its own section, so a
# from-spawn full course run cannot measure a segment. Each run below uses the
# family that contains the expert's own segment plus its entry and exit buffer,
# which is the condition the teacher Oracle will actually use.
set -Eeuo pipefail
umask 077
LIVE=/config/Desktop/sim
OUT="$LIVE/reports/diagnostics/student_full_course_rl_d12_r03_20261114"
EVAL="$OUT/diagnostics/tard_g02_expert_family_a01"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ ! -e "$EVAL" ]] || { echo DIAGNOSTIC_OUTPUT_EXISTS; exit 75; }
[[ -z "$(ps -eo args | grep -E '[p]ython .*[/]scripts/sim.py|[p]ython .*tard_g0' || true)" ]] || { echo SIM_BUSY; exit 74; }
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F, '$1+0==0 {print $2+0}')
[[ -n "$GPU" && "$GPU" -le 256 ]] || { echo GPU_BUSY memory_mib="${GPU:-unknown}"; exit 74; }
mkdir -p "$EVAL/logs" "$EVAL/traces" "$EVAL/plans" "$EVAL/tmp"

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
export GO1_A06_OBSERVATION_D08=0 GO1_V128_FILTER_OBS=0 GO1_MULTIRES_SCAN=0 GO1_SLICE_TRAIN=0
export GO1_DR_MASS_UP=0.5 GO1_DR_PUSH_VEL=0 GO1_DR_MOTOR_PCT=0.02 GO1_DR_COM_SCALE=0.25
export GO1_DR_FRICTION_STATIC_MIN=0.5 GO1_DR_FRICTION_STATIC_MAX=1.3 GO1_DR_FRICTION_DYNAMIC_MIN=0.4 GO1_DR_FRICTION_DYNAMIC_MAX=1.1
export GO1_OBS_DELAY_STEPS=0 GO1_OBS_DELAY_RANDOM=0 GO1_OBS_NOISE_STD=0 GO1_OBS_BIAS_RAD=0 GO1_OBS_SCAN_DROPOUT=0

run_one() {
  local name="$1" family="$2" ckpt="$3"
  local plan="$EVAL/plans/${name}_${family}_32.json"
  /root/env_isaaclab/bin/python -B - "$plan" "$family" <<'PY'
import json, sys
path, family = sys.argv[1], sys.argv[2]
json.dump({
    "stage": 0, "temperature": 1.0, "target_level": 1,
    "allowed_speed_levels": [0, 1, 2, 3, 4],
    "families": [family] * 32, "difficulty": [0.1] * 32,
    "speed_level": [0] * 32, "speed_min": 0.35, "speed_max": 0.8,
}, open(path, "w"), indent=1)
PY
  echo "=== EXPERT_START $name family=$family plan=$plan"
  sha256sum "$ckpt"
  GO1_TASK_PLAN="$plan" GO1_RUN_ID="tard-g02-family-$name-a01" \
  /config/Desktop/IsaacLab/isaaclab.sh -p "$LIVE/scripts/sim.py" evaluate \
    --stage stage1 --terrain lp_acrl --headless --device cuda:0 \
    --num-envs 32 --episodes 32 --episode-seconds 120 \
    --seed 20261117 \
    --checkpoint "$ckpt" \
    --episode-trace "$EVAL/traces/$name.jsonl" \
    --run-name "tard-g02-family-$name-a01" \
    --kit_args="--/log/file=$EVAL/logs/$name.kit.log" \
    > "$EVAL/logs/$name.log" 2>&1
  echo "=== EXPERT_EXIT $name rc=$?"
}

run_one entrance   combined_part_entrance   /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_entrance-s01-p1-d1/model_299.pt
run_one tire       tire_field               /config/Desktop/sim/checkpoints/stage1/2026-10-16_go1-v15-tire-teacher-s01-p1-d1/model_899.pt
run_one slopes     combined_part_slopes     /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_slopes-s01-p1-d1/model_299.pt
run_one midstairs  combined_part_midstairs  /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_midstairs-s01-p1-d1/model_299.pt
run_one junction   combined_junction        /config/Desktop/sim/checkpoints/stage1/2026-10-19_go1-v116-junction-s01-p1-d1/model_299.pt
run_one long       gaps_long                /config/Desktop/sim/checkpoints/stage1/2026-10-17_15-32-19_2026-10-17_go1-v19p4-long-teacher-s01-p1-d1/model_899.pt
run_one highstairs combined_part_highstairs  /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_highstairs-s01-p1-d1/model_299.pt
run_one general    combined                 /config/Desktop/sim/checkpoints/stage1/2026-10-18_go1-v26-triple-refine-s01-p1-d1/model_899.pt
echo "=== EXPERT_FAMILY_SWEEP_DONE"
