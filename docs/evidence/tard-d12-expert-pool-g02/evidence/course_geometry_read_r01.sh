#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
G=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/source/go1_hier_sim/go1_hier_sim/envs/geometry.py
echo "--- GAP WIDTH CONSTANTS"
grep -n "GAP_JUMP_WIDTH_M\|GAP_WIDTH\|jump_required\|rhythm" "$G" | head -30
echo "--- FINAL STAIRS / RISER SOURCE"
grep -n "final_stairs\|riser_heights\|0.17\|riser" "$G" | head -30
echo "--- COMBINED ROUTE BLOCK BUILDER"
grep -n "def _combined\|def build_tile\|course_profile\|blocks.append" "$G" | head -20
echo "--- READ_END"
