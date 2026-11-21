#!/usr/bin/env bash
# Evaluate the start-segment expert from the real spawn (course x = 0).
# Success is the reward contract's finish, set to the B3 exit (6.63 m) by
# segment_reward_tire_b3.toml. Slice spawn is off, so the robot starts exactly
# where every real run starts.
set -Eeuo pipefail
umask 077
CKPT="${1:?}"; TAG="${2:?}"; NUM="${3:-16}"
LIVE=/config/Desktop/sim
WS="$LIVE/reports/diagnostics/tard_g02_workspace"
EVAL="$WS/reports/start_segment_eval_${TAG}"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ ! -e "$EVAL" ]] || { echo DIAGNOSTIC_OUTPUT_EXISTS "$EVAL"; exit 75; }
[[ -z "$(ps -eo args | grep -E '[p]ython .*[/]scripts/sim.py' || true)" ]] || { echo SIM_BUSY; exit 74; }
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F, '$1+0==0 {print $2+0}')
[[ -n "$GPU" && "$GPU" -le 256 ]] || { echo GPU_BUSY memory_mib="${GPU:-unknown}"; exit 74; }
mkdir -p "$EVAL/logs" "$EVAL/traces" "$EVAL/plans" "$EVAL/tmp"
/root/env_isaaclab/bin/python -B - "$EVAL/plans/course_$NUM.json" "$NUM" <<'PY'
import json, sys
json.dump({
    "stage": 0, "temperature": 1.0, "target_level": 1,
    "allowed_speed_levels": [0, 1, 2, 3, 4],
    "families": ["combined"] * int(sys.argv[2]), "difficulty": [0.1] * int(sys.argv[2]),
    "speed_level": [0] * int(sys.argv[2]), "speed_min": 0.35, "speed_max": 0.8,
}, open(sys.argv[1], "w"), indent=1)
print("PLAN_WRITTEN")
PY
export DISPLAY=:1 __GLX_VENDOR_LIBRARY_NAME=nvidia CUDA_VISIBLE_DEVICES=0
export TMPDIR="$EVAL/tmp" PYTHONPATH="$WS/source/go1_hier_sim"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ISAACLAB_PATH=/config/Desktop/IsaacLab VIRTUAL_ENV=/root/env_isaaclab
export LD_LIBRARY_PATH="$LIVE/.runtime-libs/nvidia/cudnn/lib"
export GO1_PPO_CONFIG_PATH="$WS/configs/ppo.json"
export GO1_REWARD_CONFIG_PATH="$WS/configs/segment_reward_tire_b3.toml"
export GO1_TASK_PLAN="$EVAL/plans/course_$NUM.json"
export GO1_SIMPLIFY_COURSE=1
export GO1_POLICY_VARIANT=map_attn_v3 GO1_V8_TERRAIN_CONTROL=1
export GO1_FULL_RELAY_D10=0 GO1_D11_STUDENT_ONLY=0 GO1_D11_STRICT_FIRST=0 GO1_DDP_BACKEND=gloo
export GO1_SLICE_TRAIN=0
export GO1_V29_TEACHER_DISTILL=0 GO1_V19_PRELAUNCH_REWARD=0 GO1_V19_COMBINED=0
export GO1_A06_OBSERVATION_D08=0 GO1_V128_FILTER_OBS=0 GO1_MULTIRES_SCAN=0
export GO1_DR_MASS_UP=0.5 GO1_DR_PUSH_VEL=0 GO1_DR_MOTOR_PCT=0.02 GO1_DR_COM_SCALE=0.25
export GO1_DR_FRICTION_STATIC_MIN=0.5 GO1_DR_FRICTION_STATIC_MAX=1.3 GO1_DR_FRICTION_DYNAMIC_MIN=0.4 GO1_DR_FRICTION_DYNAMIC_MAX=1.1
export GO1_OBS_DELAY_STEPS=0 GO1_OBS_DELAY_RANDOM=0 GO1_OBS_NOISE_STD=0 GO1_OBS_BIAS_RAD=0 GO1_OBS_SCAN_DROPOUT=0
sha256sum "$CKPT"
GO1_RUN_ID="tard-start-eval-${TAG}" \
/config/Desktop/IsaacLab/isaaclab.sh -p "$LIVE/scripts/sim.py" evaluate \
  --stage stage1 --terrain lp_acrl --headless --device cuda:0 \
  --num-envs "$NUM" --episodes "$NUM" --episode-seconds 60 --seed 20261117 \
  --checkpoint "$CKPT" \
  --episode-trace "$EVAL/traces/start.jsonl" \
  --run-name "tard-start-eval-${TAG}" \
  --kit_args="--/log/file=$EVAL/logs/start.kit.log" > "$EVAL/logs/start.log" 2>&1
echo "START_EVAL_EXIT rc=$?"
