#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/source/go1_hier_sim/go1_hier_sim
echo "--- SLICE VARS INIT"
grep -n "_slice_spawn\|_slice_goal\|_slice_anchor" "$WS/envs/runtime.py" | head -20
echo "--- SUCCESS / REACHED LOGIC"
sed -n '1815,1875p' "$WS/envs/runtime.py"
echo "--- SUCCESS WRITES"
grep -n "self._success" "$WS/envs/runtime.py" | head -20
echo "--- READ_END"
