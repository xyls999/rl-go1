#!/usr/bin/env bash
# Supervisor: four-GPU DDP training of the jump teacher on the gaps_long family.
# Usage: jump_teacher_supervisor_r01.sh <iterations> <tag> [init_ckpt]
set -Eeuo pipefail
trap '' HUP
ITER="${1:?}"; TAG="${2:?}"
INIT="${3:-/config/Desktop/sim/checkpoints/stage1/go1-v1333-longgap-simple-reward-warmstart900-a06-r03/model_899.pt}"
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace
LIVE=/config/Desktop/sim
REWARD="$LIVE/reports/diagnostics/student_full_course_rl_d12_r03_20261114/evidence/simple_reward.toml"
TRAIN="$WS/reports/train_jump_${TAG}"
PLAN="$TRAIN/plans/gaps_long_128.json"
RUN_ID="tard-jump-teacher-${TAG}"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ ! -e "$TRAIN" ]] || { echo TRAIN_OUTPUT_EXISTS "$TRAIN"; exit 75; }
[[ -z "$(ps -eo args | grep -E '[p]ython .*[/]scripts/sim.py' || true)" ]] || { echo SIM_BUSY; exit 74; }
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
  /root/env_isaaclab/bin/python -c 'import sys; a=[[int(x) for x in s.split(",")] for s in sys.stdin]; assert [r[0] for r in a]==[0,1,2,3] and all(r[1]<=256 and r[2]==0 for r in a),a; print("ALL_GPUS_IDLE",a)'
sha256sum "$INIT"
mkdir -p "$TRAIN/plans"
for i in 0 1 2 3; do mkdir -p "$TRAIN/rank$i/tmp"; done
/root/env_isaaclab/bin/python -B - "$PLAN" <<'PY'
import json, sys
json.dump({
    "stage": 0, "temperature": 1.0, "target_level": 1,
    "allowed_speed_levels": [0, 1, 2, 3, 4],
    "families": ["gaps_long"] * 128, "difficulty": [0.5] * 128,
    "speed_level": [0] * 128, "speed_min": 0.35, "speed_max": 0.8,
}, open(sys.argv[1], "w"), indent=1)
print("PLAN_WRITTEN", sys.argv[1])
PY
printf 'tag=%s\niterations=%s\ninit=%s\nfamily=gaps_long\na06=1\n' "$TAG" "$ITER" "$INIT" > "$TRAIN/scope.txt"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then (set -o noclobber; printf "exit=%s\n" "$rc" > "$TRAIN/training.failed") || true; fi' EXIT
(cd "$WS" && env -i HOME="$HOME" USER="$(id -un)" PATH="/root/env_isaaclab/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" TERM=xterm CUDA_VISIBLE_DEVICES=0,1,2,3 \
  TARD_RUN_ROOT="$TRAIN" TARD_ITERATIONS="$ITER" TARD_RUN_ID="$RUN_ID" \
  TARD_INIT="$INIT" TARD_PLAN="$PLAN" TARD_REWARD="$REWARD" \
  /root/env_isaaclab/bin/torchrun --standalone --nproc_per_node=4 --no-python /bin/bash "$WS/evidence_jump_rank.sh")
compgen -G "$WS/checkpoints/stage1/$RUN_ID/model_*.pt" >/dev/null || { echo CHECKPOINT_MISSING; exit 78; }
printf 'completed\n' > "$TRAIN/training.completed"
echo JUMP_TRAIN_COMPLETED "$RUN_ID"
