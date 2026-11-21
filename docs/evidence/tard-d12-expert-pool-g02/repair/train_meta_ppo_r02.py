"""PPO for the meta selector with DENSE per-decision rewards and 4-GPU data.

Reward per decision = forward progress since the previous decision, with the
death penalty charged on the last decision of a failed episode. That gives every
decision its own credit instead of one sparse episode return.
"""
import collections
import json
import sys

import torch
from torch import nn

sys.path.insert(0, "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/repair")
from meta_selector import MetaSelector, usage_trajectory  # noqa: E402

CLIP, EPOCHS, LR = 0.2, 6, 3e-3
DEATH_PENALTY = 5.0


class Value(nn.Module):
    def __init__(self, features=26, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, hidden), nn.ELU(),
                                 nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main(ckpt_in, ckpt_out, *paths, epochs=EPOCHS):
    logs = [p for p in paths if p.endswith(".jsonl") and "decisions" in p]
    traces = [p for p in paths if p.endswith(".jsonl") and "trace" in p]

    import re

    def group_id(path):
        # decisions_r3_g1.jsonl and trace_r3_g1.jsonl must share one key
        match = re.search(r"r(\d+)_g(\d+)", path)
        if match is None:
            raise SystemExit(f"cannot derive group from {path}")
        return f"r{match.group(1)}_g{match.group(2)}"

    decisions = collections.defaultdict(list)
    for path in logs:
        gid = group_id(path)
        for line in open(path):
            row = json.loads(line)
            decisions[(gid, row["env_id"])].append(row)

    trace = {}
    for path in traces:
        gid = group_id(path)
        for line in open(path):
            row = json.loads(line)
            trace[(gid, row["env_id"])] = row

    feats, idx, logp_old, rewards = [], [], [], []
    finals = []
    for key in sorted(decisions):
        rows = decisions[key]
        tr = trace.get(key)
        if tr is None:
            continue
        died = bool(tr.get("fallen") or tr.get("fell_into_gap") or tr.get("out_of_bounds"))
        final_x = float(tr.get("course_x") or rows[-1]["course_x"])
        finals.append(final_x)
        xs = [r["course_x"] for r in rows] + [final_x]
        for i, r in enumerate(rows):
            feats.append(r["features"])
            idx.append(r["index"])
            logp_old.append(r["logp"])
            reward = xs[i + 1] - xs[i]
            if i == len(rows) - 1 and died:
                reward -= DEATH_PENALTY
            rewards.append(reward)

    if not feats:
        raise SystemExit("no usable decisions")

    X = torch.tensor(feats, dtype=torch.float32)
    I = torch.tensor(idx, dtype=torch.long)
    Lold = torch.tensor(logp_old, dtype=torch.float32)
    R = torch.tensor(rewards, dtype=torch.float32)
    disc = 0.99
    # discounted return-to-go per decision, grouped by episode order
    returns = torch.zeros_like(R)
    running = 0.0
    for i in range(len(R) - 1, -1, -1):
        running = float(R[i]) + disc * running
        returns[i] = running

    policy = MetaSelector()
    policy.load_state_dict(torch.load(ckpt_in, map_location="cpu")["model"])
    value = Value()
    vopt = torch.optim.Adam(value.parameters(), lr=5e-3)
    for _ in range(300):
        vopt.zero_grad()
        torch.nn.functional.mse_loss(value(X), returns).backward()
        vopt.step()
    with torch.no_grad():
        adv = returns - value(X)
    adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)

    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    last = float("nan")
    for _ in range(epochs):
        opt.zero_grad()
        logits = policy(X)
        logp = torch.log_softmax(logits, dim=-1).gather(1, I[:, None]).squeeze(1)
        ratio = torch.exp(logp - Lold)
        surr = torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv)
        ent = torch.distributions.Categorical(logits=logits).entropy().mean()
        (-surr.mean() - 0.01 * ent).backward()
        opt.step()
        last = float(-surr.mean())
    torch.save({"model": policy.state_dict()}, ckpt_out)
    print(f"PPO episodes={len(finals)} decisions={len(feats)} "
          f"mean_final_x={sum(finals)/len(finals):.2f} mean_step_reward={R.mean():.4f} loss={last:.3f}")
    first = sorted(decisions)[0]
    runs = usage_trajectory([r["index"] for r in decisions[first]], [f"e{i}" for i in range(8)])
    print("usage_trajectory(first env): %s" % (runs[:5],))


if __name__ == "__main__":
    main(*sys.argv[1:])
