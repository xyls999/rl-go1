#!/usr/bin/env bash
# Per-teacher independent segment test on the simplified course.
#
# Each of the eight existing teachers runs alone, from just before its own
# segment, with the absolute segment spawn and entry-speed randomisation, and
# is credited only when it reaches that segment's exit. No teacher pool, no
# relay, no student.
set -Eeuo pipefail
umask 077
LIVE=/config/Desktop/sim
WS="$LIVE/reports/diagnostics/tard_g02_workspace"
OUT="$WS/reports/teacher_matrix_nov_a01"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
[[ ! -e "$OUT" ]] || { echo OUTPUT_EXISTS; exit 75; }
mkdir -p "$OUT/logs"
SUMMARY="$OUT/summary.txt"
export GO1_ENTRY_VX_MIN=0 GO1_ENTRY_VX_MAX=0 GO1_ENTRY_YAW_RAD=0
: > "$SUMMARY"

CK=(
  "/config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_entrance-s01-p1-d1/model_299.pt"
  "/config/Desktop/sim/checkpoints/stage1/2026-10-16_go1-v15-tire-teacher-s01-p1-d1/model_899.pt"
  "/config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_slopes-s01-p1-d1/model_299.pt"
  "/config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_midstairs-s01-p1-d1/model_299.pt"
  "/config/Desktop/sim/checkpoints/stage1/2026-10-19_go1-v116-junction-s01-p1-d1/model_299.pt"
  "/config/Desktop/sim/checkpoints/stage1/2026-10-17_15-32-19_2026-10-17_go1-v19p4-long-teacher-s01-p1-d1/model_899.pt"
  "/config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_highstairs-s01-p1-d1/model_299.pt"
  "/config/Desktop/sim/checkpoints/stage1/2026-10-18_go1-v26-triple-refine-s01-p1-d1/model_899.pt"
)
SEGS=(entrance tire_b3 slopes midstairs junction long highstairs tire_b12)
SPAWNS=(0.30 3.70 6.75 11.75 15.85 15.85 23.30 30.05)
GOALS=(3.645 6.625 11.628 15.020 17.631 20.258 29.878 34.098)
TAGS=(nv_entrance nv_tire nv_slopes nv_midstairs nv_junction nv_long nv_highstairs nv_general)

for i in "${!SEGS[@]}"; do
  seg="${SEGS[$i]}"; spawn="${SPAWNS[$i]}"; goal="${GOALS[$i]}"; ck="${CK[$i]}"; tag="${TAGS[$i]}"
  echo "=== TEACHER_TEST ${tag} seg=${seg} spawn=${spawn} goal=${goal}" | tee -a "$SUMMARY"
  if bash /tmp/tard_segentry.sh "$seg" "$spawn" "$goal" "$ck" "$tag" 32 >> "$OUT/logs/${tag}.log" 2>&1; then
    report="$WS/reports/evaluate_stage1_tard-segentry-${seg}-${tag}.json"
    /root/env_isaaclab/bin/python -B - "$report" "$tag" "$seg" "$SUMMARY" <<'PY'
import json, sys
path, tag, seg, summary = sys.argv[1:5]
d = json.load(open(path))
line = (f"RESULT {tag} seg={seg} success={d.get('success_rate')} "
        f"fallen={d.get('fallen_rate')} gap={d.get('fell_into_gap_rate')} "
        f"timeout={d.get('timeout_rate')} episodes={d.get('episodes')}")
print(line)
open(summary, "a").write(line + "\n")
PY
  else
    echo "FAIL ${tag}" | tee -a "$SUMMARY"
  fi
done
echo "=== MATRIX_DONE" | tee -a "$SUMMARY"
