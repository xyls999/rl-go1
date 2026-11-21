"""Insert the episode-trace argument into the expert sweep script.

Written as a file because inline heredocs keep unescaping the trailing
continuation backslash.
"""

PATH = "docs/evidence/tard-d12-expert-pool-g02/evidence/expert_segment_sweep_r01.sh"
BACKSLASH = chr(92)

with open(PATH, encoding="utf-8", newline="") as handle:
    lines = handle.read().replace("\r\n", "\n").split("\n")

out = []
for line in lines:
    out.append(line)
    if line.strip().startswith("--checkpoint"):
        out.append(
            "    --episode-trace " + '"$EVAL/traces/$name.jsonl" ' + BACKSLASH
        )

with open(PATH, "w", encoding="utf-8", newline="\n") as handle:
    handle.write("\n".join(out))

print([line.strip() for line in out if "episode-trace" in line])
