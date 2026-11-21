#!/usr/bin/env bash
# Sequentially retrain and re-evaluate the failing TARD segments.
#
# Each step: four-GPU DDP training from the current frozen expert with the
# segment reward and entry randomisation, then a segment-entry evaluation on
# the unchanged course. The lock is held by this supervisor and inherited by
# every child, so no other simulator run can interleave.
set -Eeuo pipefail
trap '' HUP
WS=/config/Desktop/sim/reports/diagnostics/tard_g02_workspace
SUP=/tmp/tard_exp_sup2.sh
EVAL=/tmp/tard_eval_seg.sh
SUMMARY="$WS/reports/segment_chain_summary_r01.txt"
[[ -e /proc/$$/fd/9 ]] && flock -n -E 73 9 || { echo LOCK_NOT_INHERITED; exit 73; }
: > "$SUMMARY"

step() {
  local seg="$1" spawn="$2" goal="$3" init="$4" iters="$5" tag="$6"
  echo "=== CHAIN_TRAIN $seg $tag" | tee -a "$SUMMARY"
  if bash "$SUP" "$seg" "$spawn" "$goal" "$init" "$iters" "$tag" >> "$WS/reports/chain_${seg}_${tag}.log" 2>&1; then
    echo "CHAIN_TRAIN_OK $seg $tag" | tee -a "$SUMMARY"
  else
    echo "CHAIN_TRAIN_FAIL $seg $tag rc=$?" | tee -a "$SUMMARY"
    return 0
  fi
  local ckpt
  ckpt=$(ls -1 "$WS/checkpoints/stage1/tard-g02-exp-${seg}-${tag}"/model_*.pt | sort -V | tail -1)
  echo "CHAIN_CKPT $seg $ckpt" | tee -a "$SUMMARY"
  if bash "$EVAL" "$seg" "$spawn" "$goal" "$ckpt" "$tag" >> "$WS/reports/chain_eval_${seg}_${tag}.log" 2>&1; then
    local report="$WS/reports/evaluate_stage1_tard-g02-eval-${seg}-${tag}.json"
    /root/env_isaaclab/bin/python -B - "$report" "$seg" "$tag" "$SUMMARY" <<'PY'
import json, sys
path, seg, tag, summary = sys.argv[1:5]
d = json.load(open(path))
line = f"CHAIN_RESULT {seg} {tag} success={d.get('success_rate')} fallen={d.get('fallen_rate')} gap={d.get('fell_into_gap_rate')}"
print(line)
open(summary, "a").write(line + "\n")
PY
  else
    echo "CHAIN_EVAL_FAIL $seg $tag" | tee -a "$SUMMARY"
  fi
}

step highstairs 23.90 30.28 /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_highstairs-s01-p1-d1/model_299.pt 250 entry02
step long       16.10 20.66 /config/Desktop/sim/checkpoints/stage1/2026-10-17_15-32-19_2026-10-17_go1-v19p4-long-teacher-s01-p1-d1/model_899.pt 250 entry01
step junction   15.20 17.76 /config/Desktop/sim/checkpoints/stage1/2026-10-19_go1-v116-junction-s01-p1-d1/model_299.pt 250 entry01
step midstairs  11.90 15.02 /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_midstairs-s01-p1-d1/model_299.pt 250 entry01
step slopes     6.90  11.63 /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_slopes-s01-p1-d1/model_299.pt 250 entry01
step entrance   0.30  3.65  /config/Desktop/sim/checkpoints/stage1/2026-10-27_go1-v110t-combined_part_entrance-s01-p1-d1/model_299.pt 250 entry01
echo "CHAIN_DONE" | tee -a "$SUMMARY"
