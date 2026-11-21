#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
date -Is
SRC="$LIVE/reports/diagnostics/student_full_course_rl_d12_r03_20261114/workspace/source/go1_hier_sim/go1_hier_sim"
echo "--- SPAWN / RESET ENV VARS"
grep -rn "GO1_SLICE_SPAWN\|_slice_spawn\|spawn_offset\|SPAWN_LIST\|GO1_SPAWN" "$SRC" | head -20
echo "--- RESET EVENTS IN CONFIG"
grep -n "reset_root_state\|reset_scene\|EventTermCfg\|def reset_" "$SRC/envs/config.py" | head -25
echo "--- POSE RANDOMIZATION"
grep -n "pose_range\|yaw" "$SRC/envs/config.py" | head -20
echo "--- HOME/RESET IN RUNTIME"
grep -n "def reset\|init_state\|root_state\|write_root" "$SRC/envs/runtime.py" | head -20
echo "--- SPAWN_AUDIT_END"
