"""Enable the leap payoff in a segment reward config.

`simple_reward.toml` ships `[leap_clear] weight = 0.0` and
`[gap_intrusion] weight = 0.0`, so nothing ever rewards clearing a void: the
0.29-0.30 m gaps at B7-B9 stay unlearnable. This writes a copy with both terms
active, keeping every other value untouched.
"""

import re

SOURCE = "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/configs/segment_reward_long.toml"
TARGET = "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/configs/segment_reward_jumps.toml"

LEAP = 1.5
INTRUSION = -0.5

text = open(SOURCE, encoding="utf-8").read()


def set_weight(text, section, value):
    pattern = rf"(\[{section}\][^\[]*?weight = )[0-9.]+"
    new, count = re.subn(pattern, lambda m: f"{m.group(1)}{value}", text, count=1)
    if count != 1:
        raise SystemExit(f"could not set weight for {section}")
    return new


text = set_weight(text, "leap_clear", LEAP)
text = set_weight(text, "gap_intrusion", INTRUSION)
with open(TARGET, "w", encoding="utf-8") as handle:
    handle.write(text)

for line in text.split("\n"):
    if line.startswith("[leap_clear]") or line.startswith("[gap_intrusion]"):
        print("SECTION", line)
print("WROTE", TARGET)

block = text.split("[leap_clear]")[1].split("[")[0]
print("LEAP_BLOCK", " | ".join(x.strip() for x in block.strip().split("\n") if x.strip() and not x.strip().startswith("#")))
