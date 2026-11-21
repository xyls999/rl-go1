#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace
echo "--- RUN SCOPE"
cat "$WS/reports/train_full_simpl01/scope.txt"
echo "--- INIT CHECKPOINT HASH"
sha256sum "$WS/checkpoints/stage1/tard-g02-exp-jumps-chain02/model_2499.pt"
echo "--- REWARD FILE"
echo "$WS/configs/segment_reward_finish.toml"
echo "--- ACTIVE WEIGHTS"
grep -nE "^\[|^weight" "$WS/configs/segment_reward_finish.toml" | paste - - 2>/dev/null | head -60
echo "--- SPEC_END"
