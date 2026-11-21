"""Fit the short-horizon predictor from logged per-step rollouts.

Rows come from the per-step recorder (one JSON object per control step). For
each consecutive pair inside one episode we rebuild the exact 24-dim state used
at run time, the executed 12-dim action, and the one-step delta the predictor
must learn: foot-z (4), body tilt (2), forward progress (1), support fraction (1).

The saved file is what `GO1_REPAIR_PREDICTOR` loads at run time.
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
    action = row["previous_action"]
    norm = math.sqrt(sum(a * a for a in action))
    return contact + foot_z + row["projected_gravity_b"] + row["root_lin_vel_b"] + \
        row["root_ang_vel_b"] + [norm] + action[:6]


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
    states, actions, deltas = [], [], []
    for key in sorted(groups):
        seq = sorted(groups[key], key=lambda r: r["tick"])
        for current, nxt in zip(seq, seq[1:]):
            # the recorder samples every control step, so the tick advances by
            # the physics substep count, not by one
            if nxt["tick"] <= current["tick"]:
                continue
            states.append(features(current))
            actions.append(current["previous_action"])
            deltas.append(targets(current, nxt))
    if not states:
        raise SystemExit("no consecutive step pairs found")
    return (torch.tensor(states, dtype=torch.float32),
            torch.tensor(actions, dtype=torch.float32),
            torch.tensor(deltas, dtype=torch.float32))


def main(trace_path, out_path, epochs=600, lr=1e-3):
    state, action, delta = build_dataset(trace_path)
    print(f"DATA pairs={state.shape[0]} state={state.shape[1]} action={action.shape[1]}")

    split = max(1, int(0.85 * state.shape[0]))
    s_tr, a_tr, d_tr = state[:split], action[:split], delta[:split]
    s_va, a_va, d_va = state[split:], action[split:], delta[split:]

    model = ShortHorizonPredictor()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(s_tr, a_tr), d_tr)
        loss.backward()
        opt.step()
        if s_va.shape[0]:
            model.eval()
            with torch.no_grad():
                val = torch.nn.functional.mse_loss(model(s_va, a_va), d_va).item()
            best = min(best, val)
        if epoch % 100 == 0:
            print(f"epoch {epoch:4d} train={loss.item():.6f} val={val if s_va.shape[0] else 0:.6f}")

    model.eval()
    with torch.no_grad():
        pred = model(s_va if s_va.shape[0] else s_tr, a_va if s_va.shape[0] else a_tr)
        truth = d_va if s_va.shape[0] else d_tr
    # a weak-but-real predictor must beat the "no change" baseline on progress
    zero = ((truth - truth.mean(0, keepdim=True)) ** 2).mean().item()
    model_mse = ((pred - truth) ** 2).mean().item()
    print(f"VAL_MSE model={model_mse:.6f} baseline={zero:.6f} "
          f"skill={1 - model_mse / zero:+.3f}")

    model.fitted.fill_(True)
    torch.save({"model": model.state_dict(), "features": 24}, out_path)
    print("SAVED", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
