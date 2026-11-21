#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
echo "--- A06 VALIDATE_MODEL RULE"
sed -n '1,40p' "$LIVE/reports/diagnostics/tard_g02_workspace/source/go1_hier_sim/go1_hier_sim/envs/a06_observation_d08.py"
echo "--- CANDIDATE CHECKPOINTS"
find "$LIVE/checkpoints/stage1" -maxdepth 1 -type d -iname '*a06*' | sort | head -20
echo "--- model_899 in a06 dirs"
find "$LIVE/checkpoints/stage1" -maxdepth 2 -path '*a06*' -name 'model_899.pt' | head -10
echo "--- LOCATE_END"
