#!/usr/bin/env python3
"""Create an isolated TARD workspace and fix the accumulating slice spawn.

The deployed runtime adds GO1_SLICE_SPAWN_X to the robot's *current* pose on
every reset, so repeated resets inside one evaluation walk the robot forward by
one offset each time. For a segment-entry measurement the offset must be applied
relative to the fixed environment origin plus the original spawn offset.

This script:
  1. copies the deployed source and configs to a new isolated workspace,
  2. rewrites only the slice-spawn branch of HierarchicalRuntime.reset,
  3. prints the patched region so the change is reviewable.
It does not touch the deployed D12 workspace.
"""

import os
import shutil
import sys

LIVE = "/config/Desktop/sim"
D12 = f"{LIVE}/reports/diagnostics/student_full_course_rl_d12_r03_20261114"
TARGET = f"{LIVE}/reports/diagnostics/tard_g02_workspace"

SRC_IN = f"{D12}/workspace/source/go1_hier_sim"
CFG_IN = f"{D12}/workspace/configs"


def copy_tree():
    if os.path.exists(TARGET):
        raise SystemExit(f"target already exists: {TARGET}")
    ignore = shutil.ignore_patterns(".venv", "__pycache__", "*.pyc")
    shutil.copytree(SRC_IN, f"{TARGET}/source/go1_hier_sim", ignore=ignore)
    shutil.copytree(CFG_IN, f"{TARGET}/configs")
    os.makedirs(f"{TARGET}/reports", exist_ok=True)
    os.makedirs(f"{TARGET}/checkpoints", exist_ok=True)
    print("COPIED", TARGET)


OLD_BRANCH = """        elif self._slice_spawn > 0.0:
            pose = torch.cat((
                self.robot.data.root_link_pos_w[ids] \\
                + torch.tensor([self._slice_spawn, 0.0, 0.0], device=self.device),
                self.robot.data.root_link_quat_w[ids]), dim=-1)"""

NEW_BRANCH = """        elif self._slice_spawn > 0.0:
            # Segment-entry spawn must be absolute: the deployed version added
            # the offset to the robot's current pose, so repeated resets inside
            # one evaluation walked the robot forward by one offset per reset.
            # Anchor the slice offset to the fixed environment origin plus the
            # original spawn offset captured on the first reset.
            origin = self.env.scene.env_origins[ids]
            anchor = origin + self._slice_anchor[ids]
            pose = torch.cat((
                anchor + torch.tensor([self._slice_spawn, 0.0, 0.0], device=self.device),
                self.robot.data.root_link_quat_w[ids]), dim=-1)"""

ANCHOR_INIT_OLD = """        self._safe_pos = self.robot.data.root_link_pos_w.clone()"""

ANCHOR_INIT_NEW = """        # Fixed spawn anchor for absolute segment-entry placement; captured on
        # the first reset before any slice offset is applied.
        self._slice_anchor = None
        self._safe_pos = self.robot.data.root_link_pos_w.clone()"""

ANCHOR_CAPTURE_OLD = """    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return"""

ANCHOR_CAPTURE_NEW = """    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return
        if self._slice_anchor is None:
            self._slice_anchor = (
                self.robot.data.root_link_pos_w - self.env.scene.env_origins).clone()"""


def patch():
    path = f"{TARGET}/source/go1_hier_sim/go1_hier_sim/envs/runtime.py"
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    replacements = [
        ("slice branch", OLD_BRANCH, NEW_BRANCH),
        ("slice anchor init", ANCHOR_INIT_OLD, ANCHOR_INIT_NEW),
        ("slice anchor capture", ANCHOR_CAPTURE_OLD, ANCHOR_CAPTURE_NEW),
    ]
    for label, old, new in replacements:
        if text.count(old) != 1:
            raise SystemExit(f"patch anchor not unique for {label}: {text.count(old)}")
        text = text.replace(old, new)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print("PATCHED", path)


def show():
    path = f"{TARGET}/source/go1_hier_sim/go1_hier_sim/envs/runtime.py"
    lines = open(path, encoding="utf-8").read().split("\n")
    for index, line in enumerate(lines):
        if "Segment-entry spawn must be absolute" in line:
            start = max(0, index - 6)
            for offset in range(start, min(len(lines), index + 14)):
                print(f"{offset + 1:6d} {lines[offset]}")
    print("SHOWN")


if __name__ == "__main__":
    if sys.argv[1] == "create":
        copy_tree()
        patch()
        show()
    else:
        show()
