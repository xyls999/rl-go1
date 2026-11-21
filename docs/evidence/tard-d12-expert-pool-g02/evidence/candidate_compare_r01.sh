#!/usr/bin/env bash
# Compare every available specialist checkpoint on the three failing features.
#
# The earlier single-choice test used only the checkpoint named in
# teachers_v117.json. This runs all plausible alternatives on the same segment,
# with the same harness (simplified course, segment spawn, zero entry speed),
# so the question "is the chosen teacher the best one" gets measured.
set -Eeuo pipefail
umask 077
LIVE=/config/Desktop/sim
WS="$LIVE/reports/diagnostics/tard_g02_workspace"
CK=/config/Desktop/sim/checkpoints/stage1
OUT="$WS/reports/candidate_compare_a01"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ ! -e "$OUT" ]] || { echo OUTPUT_EXISTS; exit 75; }
mkdir -p "$OUT/logs"
SUMMARY="$OUT/summary.txt"
: > "$SUMMARY"
export GO1_ENTRY_VX_MIN=0 GO1_ENTRY_VX_MAX=0 GO1_ENTRY_YAW_RAD=0

run_case() {
  local seg="$1" spawn="$2" goal="$3" dir="$4" tag="$5"
  local ckpt
  ckpt=$(ls -1 "$CK/$dir"/model_*.pt 2>/dev/null | sort -V | tail -1)
  if [[ -z "$ckpt" ]]; then
    echo "MISSING $tag $dir" | tee -a "$SUMMARY"
    return 0
  fi
  echo "=== CASE $tag seg=$seg dir=$dir ckpt=${ckpt##*/}" | tee -a "$SUMMARY"
  if bash /tmp/tard_segentry.sh "$seg" "$spawn" "$goal" "$ckpt" "$tag" 24 >> "$OUT/logs/${tag}.log" 2>&1; then
    local report="$WS/reports/evaluate_stage1_tard-segentry-${seg}-${tag}.json"
    /root/env_isaaclab/bin/python -B - "$report" "$tag" "$seg" "$dir" "$SUMMARY" <<'PY'
import json, sys
path, tag, seg, directory, summary = sys.argv[1:6]
try:
    d = json.load(open(path))
except FileNotFoundError:
    line = f"MISSING_REPORT {tag} seg={seg}"
else:
    line = (f"RESULT {tag} seg={seg} dir={directory} success={d.get('success_rate')} "
            f"fallen={d.get('fallen_rate')} gap={d.get('fell_into_gap_rate')} episodes={d.get('episodes')}")
print(line)
open(summary, "a").write(line + "\n")
PY
  else
    echo "FAIL $tag" | tee -a "$SUMMARY"
  fi
}

# jump voids B7-B9 (goal 20.258)
run_case long 15.85 20.258 go1-v1333-longgap-simple-reward-warmstart900-a06-r03 vo_a06r03
run_case long 15.85 20.258 go1-v1333-longgap-objective-aligned-warmstart900-a05 vo_a05
run_case long 15.85 20.258 go1-v1333-longgap-air-distance-warmstart900-a04 vo_a04
run_case long 15.85 20.258 2026-10-19_go1-v46-long-continuation-s01-p1-d1 vo_v46
run_case long 15.85 20.258 go1-v1327-safe-gap-cross-scratch-s01-p1-d1 vo_v1327
run_case long 15.85 20.258 go1-v1331-speed-gap-reward-s01-p1-d1 vo_v1331
run_case long 15.85 20.258 2026-10-29_go1-v129-long-mixed-segment-cont-s01-p1-d1 vo_v129long
run_case long 15.85 20.258 go1-v131-long-landingstability-s01-p1-d1 vo_v131long

# single void B7 (goal 17.631)
run_case junction 15.85 17.631 2026-10-29_go1-v129-junction-mixed-segment-cont-s01-p1-d1 ju_v129
run_case junction 15.85 17.631 go1-v131-junction-landingstability-s01-p1-d1 ju_v131

# final eight-step staircase B11 (goal 29.878)
run_case highstairs 23.30 29.878 2026-10-19_go1-v82-highstairs-s01-p1-d1 st_v82
run_case highstairs 23.30 29.878 2026-10-29_go1-v129-highstairs-mixed-segment-cont-s01-p1-d1 st_v129
run_case highstairs 23.30 29.878 2026-10-19_go1-v125a-stairs-s01-p1-d1 st_v125a
run_case highstairs 23.30 29.878 2026-10-19_go1-v78a-stairs-a-s01-p1-d1 st_v78a

echo "=== COMPARE_DONE" | tee -a "$SUMMARY"
