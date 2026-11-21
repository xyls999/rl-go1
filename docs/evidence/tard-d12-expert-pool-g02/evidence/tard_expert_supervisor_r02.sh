#!/usr/bin/env bash
# Supervisor: four-GPU DDP retraining of one TARD segment expert.
# Usage: tard_expert_supervisor_r02.sh <segment> <spawn> <goal> <init_ckpt> <iterations> <tag> [reward_toml]
set -Eeuo pipefail
trap '' HUP
SEG="${1:?}"; SPAWN="${2:?}"; GOAL="${3:?}"; INIT="${4:?}"; ITER="${5:?}"; TAG="${6:?}"
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace
LIVE=/config/Desktop/sim
REWARD="${7:-$WS/configs/segment_reward_${SEG}.toml}"
TRAIN="$WS/reports/train_${SEG}_${TAG}"
PLAN="$TRAIN/plans/course_128.json"
RUN_ID="tard-g02-exp-${SEG}-${TAG}"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ -f "$REWARD" ]] || { echo MISSING_REWARD "$REWARD"; exit 76; }
[[ ! -e "$TRAIN" ]] || { echo TRAIN_OUTPUT_EXISTS "$TRAIN"; exit 75; }
[[ -z "$(ps -eo args | grep -E '[p]ython .*[/]scripts/sim.py|[p]ython .*tard_g0' || true)" ]] || { echo SIM_BUSY; exit 74; }
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
  /root/env_isaaclab/bin/python -c 'import sys; a=[[int(x) for x in s.split(",")] for s in sys.stdin]; assert [r[0] for r in a]==[0,1,2,3] and all(r[1]<=256 and r[2]==0 for r in a),a; print("ALL_GPUS_IDLE",a)'
sha256sum "$INIT" "$REWARD"
mkdir -p "$TRAIN/plans"
for i in 0 1 2 3; do mkdir -p "$TRAIN/rank$i/tmp"; done
/root/env_isaaclab/bin/python -B - "$PLAN" <<'PY'
import json, sys
json.dump({
    "stage": 0, "temperature": 1.0, "target_level": 1,
    "allowed_speed_levels": [0, 1, 2, 3, 4],
    "families": ["combined"] * 128, "difficulty": [0.1] * 128,
    "speed_level": [0] * 128, "speed_min": 0.35, "speed_max": 0.8,
}, open(sys.argv[1], "w"), indent=1)
print("PLAN_WRITTEN", sys.argv[1])
PY
printf 'segment=%s\nspawn=%s\ngoal=%s\ninit=%s\niterations=%s\nreward=%s\n' \
  "$SEG" "$SPAWN" "$GOAL" "$INIT" "$ITER" "$REWARD" > "$TRAIN/scope.txt"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then (set -o noclobber; printf "exit=%s\n" "$rc" > "$TRAIN/training.failed") || true; fi' EXIT
(cd "$WS" && env -i HOME="$HOME" USER="$(id -un)" PATH="/root/env_isaaclab/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" TERM=xterm CUDA_VISIBLE_DEVICES=0,1,2,3 \
  TARD_RUN_ROOT="$TRAIN" TARD_ITERATIONS="$ITER" TARD_RUN_ID="$RUN_ID" \
  TARD_SPAWN="$SPAWN" TARD_GOAL="$GOAL" TARD_INIT="$INIT" TARD_PLAN="$PLAN" TARD_REWARD="$REWARD" \
  /root/env_isaaclab/bin/torchrun --standalone --nproc_per_node=4 --no-python /bin/bash "$WS/evidence_rank.sh")
compgen -G "$WS/checkpoints/stage1/$RUN_ID/model_*.pt" >/dev/null || { echo CHECKPOINT_MISSING; exit 78; }
printf 'completed\n' > "$TRAIN/training.completed"
echo TRAIN_COMPLETED "$RUN_ID"
