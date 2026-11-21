#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/source/go1_hier_sim/go1_hier_sim
sed -n '520,575p' "$WS/envs/runtime.py"
echo "--- A06 GUARD REGION"
sed -n '600,650p' "$WS/envs/runtime.py"
echo "--- READ2_END"
