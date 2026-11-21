#!/usr/bin/env bash
# One DDP rank of TARD segment-expert training.
# Expects: LOCAL_RANK, WORLD_SIZE, TARD_RUN_ROOT, TARD_ITERATIONS, TARD_RUN_ID,
#          TARD_SPAWN, TARD_GOAL, TARD_INIT, TARD_PLAN, TARD_REWARD
set -Eeuo pipefail
R="${LOCAL_RANK:?}"
OUT="${TARD_RUN_ROOT:?}"
ITERATIONS="${TARD_ITERATIONS:?}"
RUN_ID="${TARD_RUN_ID:?}"
SPAWN="${TARD_SPAWN:?}"
GOAL="${TARD_GOAL:?}"
INIT="${TARD_INIT:?}"
PLAN="${TARD_PLAN:?}"
REWARD="${TARD_REWARD:?}"
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace
LIVE=/config/Desktop/sim
mkdir -p "$OUT/rank$R/tmp"
printf 'rank=%s\nworld=%s\nrun=%s\niterations=%s\nspawn=%s\ngoal=%s\ninit=%s\n' \
  "$R" "${WORLD_SIZE:?}" "$RUN_ID" "$ITERATIONS" "$SPAWN" "$GOAL" "$INIT" > "$OUT/rank$R/rank.meta"
export TMPDIR="$OUT/rank$R/tmp"
export PYTHONPATH="$WS/source/go1_hier_sim" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ISAACLAB_PATH=/config/Desktop/IsaacLab VIRTUAL_ENV=/root/env_isaaclab
export LD_LIBRARY_PATH="$LIVE/.runtime-libs/nvidia/cudnn/lib"
export GO1_PPO_CONFIG_PATH="$WS/configs/ppo.json"
export GO1_REWARD_CONFIG_PATH="$REWARD"
export GO1_TASK_PLAN="$PLAN"
export GO1_SIMPLIFY_COURSE=1
export GO1_POLICY_VARIANT=map_attn_v3 GO1_V8_TERRAIN_CONTROL=1
export GO1_FULL_RELAY_D10=0 GO1_D11_STUDENT_ONLY=0 GO1_DDP_BACKEND=gloo GO1_RUN_ID="$RUN_ID"
export GO1_SLICE_TRAIN=1 GO1_SLICE_SPAWN_X="$SPAWN" GO1_SLICE_GOAL_X="$GOAL"
export GO1_FALL_RELATIVE=1 GO1_V19_PRELAUNCH_REWARD=0 GO1_V19_COMBINED=0 GO1_V29_TEACHER_DISTILL=0
export GO1_A06_OBSERVATION_D08=0 GO1_V128_FILTER_OBS=0 GO1_MULTIRES_SCAN=0
export GO1_DR_MASS_UP=0.5 GO1_DR_PUSH_VEL=0 GO1_DR_MOTOR_PCT=0.02 GO1_DR_COM_SCALE=0.25
export GO1_DR_FRICTION_STATIC_MIN=0.5 GO1_DR_FRICTION_STATIC_MAX=1.3 GO1_DR_FRICTION_DYNAMIC_MIN=0.4 GO1_DR_FRICTION_DYNAMIC_MAX=1.1
export GO1_OBS_DELAY_STEPS=0 GO1_OBS_DELAY_RANDOM=0 GO1_OBS_NOISE_STD=0 GO1_OBS_BIAS_RAD=0 GO1_OBS_SCAN_DROPOUT=0
exec /config/Desktop/IsaacLab/isaaclab.sh -p "$LIVE/scripts/sim.py" train --stage stage1 --terrain lp_acrl \
  --headless --device cuda:0 \
  --num-envs 128 --iterations "$ITERATIONS" --episode-seconds 60 \
  --speed-min 0.35 --speed-max 0.8 --seed 20261120 \
  --initialize-from "$INIT" \
  --run-name "$RUN_ID" --kit_args="--/log/file=$OUT/rank$R/kit.log" >"$OUT/rank$R/sim.log" 2>&1
