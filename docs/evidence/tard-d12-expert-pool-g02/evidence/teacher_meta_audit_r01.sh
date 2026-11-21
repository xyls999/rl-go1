#!/usr/bin/env bash
set -Eeuo pipefail
LIVE=/config/Desktop/sim
exec 9>"$LIVE/reports/v7_sim.lock"
flock -n -E 73 9 || { echo LOCK_BUSY; exit 73; }
echo LOCK_ACQUIRED
cd /config/Desktop/sim/checkpoints/stage1
for d in 2026-10-27_go1-v110t-combined_part_entrance-s01-p1-d1 \
         2026-10-16_go1-v15-tire-teacher-s01-p1-d1 \
         2026-10-27_go1-v110t-combined_part_slopes-s01-p1-d1 \
         2026-10-27_go1-v110t-combined_part_midstairs-s01-p1-d1 \
         2026-10-19_go1-v116-junction-s01-p1-d1 \
         2026-10-17_15-32-19_2026-10-17_go1-v19p4-long-teacher-s01-p1-d1 \
         go1-v1333-longgap-simple-reward-warmstart900-a06-r03 \
         2026-10-27_go1-v110t-combined_part_highstairs-s01-p1-d1 ; do
  echo "== $d"
  /root/env_isaaclab/bin/python -B -c "
import json,glob
p=sorted(glob.glob('$d/model_*.json'))[-1]
m=json.load(open(p)).get('metadata') or {}
print('   speed_range', m.get('speed_range'), '| course_difficulty', m.get('course_difficulty'), '| reward_variant', m.get('reward_variant'), '| contract', m.get('reward_contract'))
"
done
echo "--- SPEED RESOLUTION CODE"
G=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/source/go1_hier_sim/go1_hier_sim
grep -n "def resolve_speed_band" -A 18 "$G/envs/speed_band_v12.py" | head -30
echo "--- COURSE SPEED SCALE"
grep -n "_course_speed_scale" -A 12 "$G/envs/runtime.py" | head -24
echo "--- META_END"
