#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/configs
echo "--- JUMP PROFILE EXISTS"
ls -l "$WS/rewards_stage1_jump_v1.toml" 2>/dev/null || echo MISSING
echo "--- JUMP-RELATED SECTIONS"
grep -nE "^\[|weight|min_progress|flight|airtime|leap|gap" "$WS/rewards_stage1_jump_v1.toml" 2>/dev/null | head -40
echo "--- READ_END"
