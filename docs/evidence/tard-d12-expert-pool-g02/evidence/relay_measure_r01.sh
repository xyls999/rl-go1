#!/usr/bin/env bash
# Measure the frozen teacher pool in the deployment relay condition.
#
# Standalone segment-entry spawns are not attainable in this course: the flat
# corridors are 0.5 m and B11's first riser sits 0.24 m from any spawn. The
# deployed system instead hands over to a route teacher while the robot is
# already moving mid-stride, so the valid measurement is the D10 relay itself.
set -Eeuo pipefail
umask 077
LIVE=/config/Desktop/sim
WS="$LIVE/reports/diagnostics/tard_g02_workspace"
D12="$LIVE/reports/diagnostics/student_full_course_rl_d12_r03_20261114"
EVAL="$WS/reports/relay_measure_simpl_a01"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ ! -e "$EVAL" ]] || { echo DIAGNOSTIC_OUTPUT_EXISTS "$EVAL"; exit 75; }
[[ -z "$(ps -eo args | grep -E '[p]ython .*[/]scripts/sim.py' || true)" ]] || { echo SIM_BUSY; exit 74; }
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
export TMPDIR="$EVAL/tmp" PYTHONPATH="$WS/source/go1_hier_sim"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ISAACLAB_PATH=/config/Desktop/IsaacLab VIRTUAL_ENV=/root/env_isaaclab
export LD_LIBRARY_PATH="$LIVE/.runtime-libs/nvidia/cudnn/lib"
export GO1_PPO_CONFIG_PATH="$WS/configs/ppo.json"
export GO1_REWARD_CONFIG_PATH="$WS/configs/segment_reward_highstairs.toml"
export GO1_TASK_PLAN="$EVAL/plans/course_16.json"
export GO1_SIMPLIFY_COURSE=1
export GO1_POLICY_VARIANT=map_attn_v3 GO1_V8_TERRAIN_CONTROL=1
export GO1_FULL_RELAY_D10=1 GO1_D11_STUDENT_ONLY=0 GO1_DDP_BACKEND=gloo
export GO1_V29_TEACHER_DISTILL=1 GO1_V29_TEACHERS="$WS/configs/teachers_v117_a06.json" GO1_V29_EPS=1.0
export GO1_A06_OBSERVATION_D08=1 GO1_V128_FILTER_OBS=1 GO1_MULTIRES_SCAN=0
export GO1_V29_PART_ROUTING=1 GO1_V29_FILTER_OBS=0
export GO1_V19_PRELAUNCH_REWARD=0 GO1_V19_COMBINED=0
export GO1_DR_MASS_UP=0.5 GO1_DR_PUSH_VEL=0 GO1_DR_MOTOR_PCT=0.02 GO1_DR_COM_SCALE=0.25
export GO1_DR_FRICTION_STATIC_MIN=0.5 GO1_DR_FRICTION_STATIC_MAX=1.3 GO1_DR_FRICTION_DYNAMIC_MIN=0.4 GO1_DR_FRICTION_DYNAMIC_MAX=1.1
export GO1_OBS_DELAY_STEPS=0 GO1_OBS_DELAY_RANDOM=0 GO1_OBS_NOISE_STD=0 GO1_OBS_BIAS_RAD=0 GO1_OBS_SCAN_DROPOUT=0
GO1_RUN_ID=tard-relay-measure-a01 \
/config/Desktop/IsaacLab/isaaclab.sh -p "$LIVE/scripts/sim.py" evaluate \
  --stage stage1 --terrain lp_acrl --headless --device cuda:0 \
  --num-envs 16 --episodes 16 --episode-seconds 120 --seed 20261117 \
  --checkpoint /config/Desktop/sim/checkpoints/stage1/2026-10-18_go1-v26-triple-refine-s01-p1-d1/model_899.pt \
  --episode-trace "$EVAL/traces/relay.jsonl" \
  --run-name tard-relay-measure-a01 \
  --kit_args="--/log/file=$EVAL/logs/relay.kit.log" > "$EVAL/logs/relay.log" 2>&1
echo "RELAY_EXIT rc=$?"
