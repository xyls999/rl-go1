"""Add entry-state randomization to the slice-spawn branch.

TARD stage one requires experts to meet randomised entry speed, yaw, and base
height at the transition buffer. The deployed slice spawn teleports the robot
with zero velocity and the reset yaw, so an expert that needs a run-up starts
from a standstill 0.24 m before a 0.17 m riser and falls immediately.

This patch writes a forward entry velocity and a small yaw offset on the slice
spawn. Defaults are read from environment variables so evaluation can keep the
exact previous behaviour by setting the band to zero.
"""

PATH = (
    "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
    "source/go1_hier_sim/go1_hier_sim/envs/runtime.py"
)

OLD = """            pose = torch.cat((
                anchor + torch.tensor([self._slice_spawn, 0.0, 0.0], device=self.device),
                self.robot.data.root_link_quat_w[ids]), dim=-1)
            self.robot.write_root_pose_to_sim(pose, ids)
            self.robot.write_root_velocity_to_sim(
                torch.zeros(ids.numel(), 6, device=self.device), ids)"""

NEW = """            pose = torch.cat((
                anchor + torch.tensor([self._slice_spawn, 0.0, 0.0], device=self.device),
                self.robot.data.root_link_quat_w[ids]), dim=-1)
            # Entry-state randomization: TARD stage one requires the expert to
            # meet the transition buffer with varying speed and heading. A
            # standstill spawn 0.24 m before a riser is not a reachable entry
            # state for a gait that needs a run-up.
            entry_vx = torch.empty(ids.numel(), device=self.device).uniform_(
                self._entry_vx[0], self._entry_vx[1])
            yaw = torch.empty(ids.numel(), device=self.device).uniform_(
                -self._entry_yaw, self._entry_yaw)
            half = 0.5 * yaw
            delta = torch.stack((torch.cos(half), torch.zeros_like(half),
                                 torch.zeros_like(half), torch.sin(half)), dim=-1)
            w0, x0, y0, z0 = pose[:, 3], pose[:, 4], pose[:, 5], pose[:, 6]
            dw, dx, dy, dz = delta[:, 0], delta[:, 1], delta[:, 2], delta[:, 3]
            pose[:, 3] = dw * w0 - dx * x0 - dy * y0 - dz * z0
            pose[:, 4] = dw * x0 + dx * w0 + dy * z0 - dz * y0
            pose[:, 5] = dw * y0 - dx * z0 + dy * w0 + dz * x0
            pose[:, 6] = dw * z0 + dx * y0 - dy * x0 + dz * w0
            self.robot.write_root_pose_to_sim(pose, ids)
            velocity = torch.zeros(ids.numel(), 6, device=self.device)
            velocity[:, 0] = entry_vx
            self.robot.write_root_velocity_to_sim(velocity, ids)"""

INIT_OLD = """        self._slice_anchor = None"""

INIT_NEW = """        self._slice_anchor = None
        self._entry_vx = (
            float(os.environ.get("GO1_ENTRY_VX_MIN", "0.35")),
            float(os.environ.get("GO1_ENTRY_VX_MAX", "0.80")),
        )
        self._entry_yaw = float(os.environ.get("GO1_ENTRY_YAW_RAD", "0.05"))
        if self._entry_vx[0] < 0.0 or self._entry_vx[1] < self._entry_vx[0] or self._entry_yaw < 0.0:
            raise ValueError("entry speed band and yaw must be finite and ordered")"""

with open(PATH, encoding="utf-8") as handle:
    text = handle.read()

if "Entry-state randomization" in text:
    print("ALREADY_PATCHED")
else:
    for label, old, new in (("slice velocity", OLD, NEW), ("init", INIT_OLD, INIT_NEW)):
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"anchor not unique for {label}: {count}")
        text = text.replace(old, new)
    with open(PATH, "w", encoding="utf-8") as handle:
        handle.write(text)
    print("PATCHED")

lines = open(PATH, encoding="utf-8").read().split("\n")
for index, line in enumerate(lines):
    if "Entry-state randomization" in line:
        for offset in range(index - 4, index + 10):
            print(f"{offset + 1:6d} {lines[offset]}")
print("SHOWN")
