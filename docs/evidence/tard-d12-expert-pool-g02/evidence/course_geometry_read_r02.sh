#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
G=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/source/go1_hier_sim/go1_hier_sim/envs/geometry.py
sed -n '742,806p' "$G"
echo "--- LONG GAP CALL SITE"
sed -n '950,995p' "$G"
echo "--- READ2_END"
