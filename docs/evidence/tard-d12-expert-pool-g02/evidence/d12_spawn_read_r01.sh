#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
date -Is
SRC="$LIVE/reports/diagnostics/student_full_course_rl_d12_r03_20261114/workspace/source/go1_hier_sim/go1_hier_sim"
echo "--- SPAWN LIST PARSING (runtime 370-400)"
sed -n '370,400p' "$SRC/envs/runtime.py"
echo "--- RESET PATH (runtime 2820-2880)"
sed -n '2820,2880p' "$SRC/envs/runtime.py"
echo "--- SPAWN_READ_END"
