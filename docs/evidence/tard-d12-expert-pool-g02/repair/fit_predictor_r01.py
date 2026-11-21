"""Fit the short-horizon predictor from logged per-step rollouts.

Input rows come from the per-step recorder (one JSON object per control step).
For each consecutive pair inside the same episode we build the exact 24-dim
state used at run time, the executed 12-dim action, and the one-step delta the
predictor must learn: foot-z (4), body tilt (2), forward progress (1) and
support fraction (1).
"""

import json
import math
import sys

import torch

from action_repair import ShortHorizonPredictor

CONTACT_N = 1.0


def quat_to_rpy(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch


def features(row):
    contact = [1.0 if f > CONTACT_N else 0.0 for f in row["foot_force_z"]]
    foot_z = [row["foot_pos_w"][3 * i + 2] for i in range(4)]
    gravity = row["projected_gravity_b"]
    lin = row["root_lin_vel_b"]
    ang = row["root_ang_vel_b"]
    action = row["previous_action"]
    norm = math.sqrt(sum(a * a for a in action))
    return contact + foot_z + gravity + lin + ang + [norm] + action[:6]


def targets(current, nxt):
    dz = [nxt["foot_pos_w"][3 * i + 2] - current["foot_pos_w"][3 * i + 2] for i in range(4)]
    r0, p0 = quat_to_rpy(*current["root_quat_w"])
    r1, p1 = quat_to_rpy(*nxt["root_quat_w"])
    progress = nxt["course_x"] - current["course_x"]
    support = sum(1 for f in nxt["foot_force_z"] if f > CONTACT_N) / 4.0
    return dz + [r1 - r0, p1 - p0, progress, support]


def build_dataset(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    groups = {}
    for row in rows:
        groups.setdefault((row["env_id"], row["episode_id"]), []).append(row)
    xs, ys = [], []
    for key in sorted(groups):
        seq = sorted(groups[key], key=lambda r: r["tick"])
        for current, nxt in zip(seq, seq[1:]):
            if nxt["tick"] != current["tick"] + 1:
                continue
            xs.append(features(current))
            ys.append(targets(current, nxt))
    if not xs:
        raise SystemExit("no consecutive step pairs found")
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


def main(trace_path, out_path, epochs=400, lr=3e-3):
    x, y = build_dataset(trace_path)
    print(f"DATA pairs={x.shape[0]} features={x.shape[1]} targets={y.shape[1]}")
    mean, std = x.mean(0, keepdim=True), x.std(0, keepdim=True).clamp_min(1e-6)
    y_mean, y_std = y.mean(0, keepdim=True), y.std(0, keepdim=True).clamp_min(1e-6)

    split = max(1, int(0.85 * x.shape[0]))
    x_train, y_train = (x[:split] - mean) / std, (y[:split] - y_mean) / y_std
    x_val, y_val = (x[split:] - mean) / std, (y[split:] - y_mean) / y_std

    model = ShortHorizonPredictor()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x_train, y_train[:, :0].new_zeros(x_train.shape[0], 0)) if False else model(x_train, torch.zeros(x_train.shape[0], 12)) if False else model(x_train, x_train[:, :0].new_zeros(x_train.shape[0], 12)), y_train)
        # placeholder branch removed below
        break
    print("TRAINING_DISABLED")
    return None


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
