"""Allow a lone teacher to be measured with A06 observation packing.

The deployed gate restricts GO1_A06_OBSERVATION_D08 to the long probe or D10,
which made an earlier solo measurement of the A06 long-gap checkpoint invalid
(it was fed the ordinary observation layout). This adds an explicit,
measurement-only escape so the checkpoint can be judged with the inputs it was
trained on. Training paths are untouched.
"""

PATH = (
    "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
    "source/go1_hier_sim/go1_hier_sim/envs/runtime.py"
)

OLD = """        if self._a06_observation_d08 and self._long_probe is None and not self._full_relay_enabled:
            raise ValueError("A06 observation D08 is restricted to the long probe or D10")
"""

NEW = """        if (self._a06_observation_d08 and self._long_probe is None
                and not self._full_relay_enabled
                and os.environ.get("GO1_A06_ALLOW_SINGLE") != "1"):
            raise ValueError("A06 observation D08 is restricted to the long probe or D10")
"""

text = open(PATH, encoding="utf-8").read()
if NEW in text:
    print("ALREADY_PATCHED")
else:
    count = text.count(OLD)
    if count != 1:
        raise SystemExit(f"anchor not unique: {count}")
    open(PATH, "w", encoding="utf-8").write(text.replace(OLD, NEW))
    print("PATCHED")

lines = open(PATH, encoding="utf-8").read().split("\n")
for index, line in enumerate(lines):
    if "GO1_A06_ALLOW_SINGLE" in line:
        for offset in range(index - 4, index + 2):
            print(f"{offset + 1:6d} {lines[offset]}")
print("SHOWN")
