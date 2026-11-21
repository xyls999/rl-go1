"""Retarget the absolute-spawn sweep at a fresh output directory."""

PATH = "docs/evidence/tard-d12-expert-pool-g02/evidence/abs_segment_sweep_r01.sh"
OLD = 'EVAL="$WS/reports/segment_entry_a01"'
NEW = 'EVAL="$WS/reports/segment_entry_a02"'

with open(PATH, encoding="utf-8", newline="") as handle:
    text = handle.read().replace("\r\n", "\n")

if NEW in text:
    print("ALREADY_RETARGETED")
else:
    if text.count(OLD) != 1:
        raise SystemExit("anchor not unique")
    text = text.replace(OLD, NEW)
    with open(PATH, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print("RETARGETED")

print([line for line in text.split("\n") if line.startswith("EVAL=")])
