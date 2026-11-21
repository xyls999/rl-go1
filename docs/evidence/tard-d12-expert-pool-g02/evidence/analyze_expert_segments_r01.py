"""Route-segment measurement for the frozen TARD-D12 expert roster.

Each expert trace row is one evaluation episode on the unchanged full course.
An expert is credited with its segment when the episode ends past that
segment's end (it fell later in the course, which is allowed) and the failure
flag is not a gap fall inside the segment.
"""

import collections
import json
import statistics
import sys

BLOCKS = {
    0: ("gap", 1.30, 2.08),
    1: ("gap", 2.08, 2.86),
    2: ("gap", 2.86, 3.65),
    3: ("tire_field", 4.15, 6.63),
    4: ("slope_up", 7.13, 9.42),
    5: ("slope_down", 9.42, 11.63),
    6: ("stairs3", 12.13, 15.02),
    7: ("gap_jump", 16.32, 17.76),
    8: ("gap_jump", 17.76, 19.21),
    9: ("gap_jump", 19.21, 20.66),
    10: ("tire_field", 21.16, 23.64),
    11: ("final_stairs8", 24.14, 30.28),
    12: ("tire_field", 30.78, 33.88),
}

SEGMENTS = {
    "entrance": [0, 1, 2],
    "tire": [3, 10, 12],
    "slopes": [4, 5],
    "midstairs": [6],
    "junction": [7],
    "long": [7, 8, 9],
    "highstairs": [11],
    "general": [],
}


def load(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def main(directory):
    print("EXPERT_SEGMENT_MEASUREMENT")
    print("BLOCK_TABLE " + json.dumps({k: v for k, v in sorted(BLOCKS.items())}))
    summary = {}
    for name, blocks in SEGMENTS.items():
        path = f"{directory}/{name}.jsonl"
        try:
            rows = load(path)
        except FileNotFoundError:
            print(f"--- EXPERT {name} MISSING_TRACE")
            continue
        xs = [float(r.get("course_x") or 0.0) for r in rows]
        steps = [int(r.get("steps") or 0) for r in rows]
        flags = collections.Counter()
        for row in rows:
            for key in ("fallen", "collision", "fell_into_gap", "out_of_bounds", "success"):
                if row.get(key):
                    flags[key] += 1
        goal = max((BLOCKS[b][2] for b in blocks), default=None)
        reached = None if goal is None else sum(1 for x in xs if x >= goal)
        print(f"--- EXPERT {name} episodes={len(rows)}")
        print(
            "   x_min={:.2f} x_median={:.2f} x_max={:.2f} steps_median={}".format(
                min(xs), statistics.median(xs), max(xs), int(statistics.median(steps))
            )
        )
        print(f"   flags={dict(flags)}")
        if goal is not None:
            print(
                f"   segment_blocks={blocks} segment_end={goal:.2f} "
                f"reached_segment_end={reached}/{len(rows)} "
                f"rate={reached / len(rows):.3f}"
            )
        summary[name] = {
            "episodes": len(rows),
            "x_median": round(statistics.median(xs), 3),
            "x_max": round(max(xs), 3),
            "flags": dict(flags),
            "segment_end": goal,
            "reached_segment_end": reached,
            "rate": None if reached is None else round(reached / len(rows), 3),
        }
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))
    print("--- MEASUREMENT_END")


if __name__ == "__main__":
    main(sys.argv[1])
