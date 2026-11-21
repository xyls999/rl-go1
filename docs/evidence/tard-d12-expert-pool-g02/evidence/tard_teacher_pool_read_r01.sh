#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/source/go1_hier_sim/go1_hier_sim
echo "--- TEACHER POOL ENV VARS"
grep -rn "GO1_V29_TEACHER_DISTILL\|_v29_pool\|TEACHERS_JSON\|teachers_path\|GO1_TEACHERS" "$WS" | head -15
echo "--- RELAY CONSTRUCTION"
grep -n "FullRelay(\|full_relay =" -B 6 -A 6 "$WS/envs/runtime.py" | head -40
echo "--- READ_END"
