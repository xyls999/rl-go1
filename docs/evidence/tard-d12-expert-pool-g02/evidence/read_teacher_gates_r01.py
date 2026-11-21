"""Read each teacher's own gate evaluation from the historical reports.

The gate reports were produced when the teachers were trained, on the terrain
each teacher was made for. They answer the question "can the teacher complete
its own segment" without re-running anything.
"""

import glob
import json
import os

REPORTS = "/config/Desktop/sim/reports"

CASES = [
    ("entrance (B0-B2 small gaps)", "*v110t-combined_part_entrance*"),
    ("tire (B3/B10/B12)", "*go1-v15-tire-teacher*gate*"),
    ("slopes (B4-B5)", "*v110t-combined_part_slopes*"),
    ("midstairs (B6 three steps)", "*v110t-combined_part_midstairs*"),
    ("junction (B7 void)", "*go1-v116-junction*gate*"),
    ("long (B7-B9 voids, v19p4)", "*go1-v19p4-long-teacher*gate512*"),
    ("highstairs (B11 eight steps, v110t)", "*v110t-combined_part_highstairs*"),
    ("highstairs (B11, v82)", "*go1-v82-highstairs*gate*"),
    ("general (v26 triple refine)", "*go1-v26-triple-refine*gate*"),
]

KEYS = ("episodes", "completion_rate", "success_rate", "task_completion_rate",
        "fallen_rate", "timeout_rate", "terrain")

for label, pattern in CASES:
    matches = sorted(glob.glob(os.path.join(REPORTS, pattern)))
    if not matches:
        print(f"{label:36s} NO_GATE_REPORT")
        continue
    path = matches[0]
    try:
        data = json.load(open(path))
    except Exception as error:  # noqa: BLE001
        print(f"{label:36s} READ_ERROR {error}")
        continue
    values = " ".join(f"{k}={data.get(k)}" for k in KEYS if k in data)
    print(f"{label:36s} {values}")
    print(f"{'':36s} file={os.path.basename(path)}")
