"""Remove the three long gaps and the eight-rise staircase from the course.

The human decided these two features are dropped entirely, not shrunk. Both are
replaced by level ground of the same span, and the replacement blocks are kinds
that carry no gap/stairs metadata, so the fell-into-gap and stair checks cannot
fire on them either.

Flags (both default off; the deployed workspace is untouched):
  GO1_DROP_LONG_GAPS=1     B7-B9 voids become flat ground
  GO1_DROP_HIGH_STAIRS=1   B11 eight-rise staircase becomes flat ground
"""

PATH = (
    "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
    "source/go1_hier_sim/go1_hier_sim/envs/geometry.py"
)

OLD_GAPS = """            for _ in range(3):
                if not in_slice(cursor):
                    # Fully outside the slice: advance on flat ground, build
                    # nothing (stub gaps polluted the metadata).
                    cursor += 0.74
                    continue
                cursor = gap_block(cursor, width_lo=GAP_LONG_WIDTH_MIN,
                                   width_hi=GAP_LONG_WIDTH_MAX, rhythm=True,
                                   depth_floor=all_void_depth_floor,
                                   progress_x=unshifted_gap_cursor if junction_buffer else None)
"""

NEW_GAPS = """            drop_gaps = os.environ.get("GO1_DROP_LONG_GAPS") == "1"
            for _ in range(3):
                if not in_slice(cursor):
                    # Fully outside the slice: advance on flat ground, build
                    # nothing (stub gaps polluted the metadata).
                    cursor += 0.74
                    continue
                if drop_gaps:
                    # Authorised removal: the three consecutive voids become
                    # level ground of the same span, and the block kind carries
                    # no gap metadata so no fell-into-gap check can fire.
                    span = 0.74
                    blocks.append({"kind": "rough", "start": float(cursor),
                                   "end": float(cursor + span), "peak": 0.0})
                    cursor += span
                    shift_stage(n_pieces, n_blocks, span)
                    continue
                cursor = gap_block(cursor, width_lo=GAP_LONG_WIDTH_MIN,
                                   width_hi=GAP_LONG_WIDTH_MAX, rhythm=True,
                                   depth_floor=all_void_depth_floor,
                                   progress_x=unshifted_gap_cursor if junction_buffer else None)
"""

OLD_STAIRS = """                cursor = stairs_block(cursor, steps=8, kind="final_stairs",
                                      tread_range=(0.35, 0.35),
                                      landing_range=(0.30, 0.30),
                                      riser_height=shared_riser,
                                      high_step_rise=_simplify_high_step() * high_scale)
"""

NEW_STAIRS = """                if os.environ.get("GO1_DROP_HIGH_STAIRS") == "1":
                    # Authorised removal: the eight-rise staircase becomes level
                    # ground of the same span (8 treads + landing).
                    span = 8 * 0.35 + 0.30
                    blocks.append({"kind": "rough", "start": float(cursor),
                                   "end": float(cursor + span), "peak": 0.0})
                    cursor += span
                    shift_stage(n_pieces, n_blocks, span)
                else:
                    cursor = stairs_block(cursor, steps=8, kind="final_stairs",
                                          tread_range=(0.35, 0.35),
                                          landing_range=(0.30, 0.30),
                                          riser_height=shared_riser,
                                          high_step_rise=_simplify_high_step() * high_scale)
"""

text = open(PATH, encoding="utf-8").read()

if "GO1_DROP_LONG_GAPS" in text and "GO1_DROP_HIGH_STAIRS" in text:
    print("ALREADY_PATCHED")
else:
    for label, old, new in (("long gaps", OLD_GAPS, NEW_GAPS), ("high stairs", OLD_STAIRS, NEW_STAIRS)):
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"anchor not unique for {label}: {count}")
        text = text.replace(old, new)
    open(PATH, "w", encoding="utf-8").write(text)
    print("PATCHED")

lines = open(PATH, encoding="utf-8").read().split("\n")
for index, line in enumerate(lines):
    if "GO1_DROP_LONG_GAPS" in line or "GO1_DROP_HIGH_STAIRS" in line:
        print(f"{index + 1:6d} {line}")
print("SHOWN")
