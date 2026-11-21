"""PPO update for the meta selector from one round of decisions.

Sparse episode return, learned value baseline, clipped surrogate, several epochs
per round. This replaces the single REINFORCE step that barely moved the policy.
"""
import collections
import json
import sys

import torch
from torch import nn

sys.path.insert(0, "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/repair")
from meta_selector import MetaSelector, episode_reward, usage_trajectory  # noqa: E402

CLIP = 0.2
EPOCHS = 6
LR = 3e-3


class Value(nn.Module):
    def __init__(self, features=26, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, hidden), nn.ELU(),
                                 nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main(log_path, trace_path, ckpt_in, ckpt_out, epochs=EPOCHS):
    decisions = collections.defaultdict(list)
    for line in open(log_path):
        row = json.loads(line)
        decisions[row["env_id"]].append(row)
    trace = {}
    for line in open(trace_path):
        row = json.loads(line)
        trace.setdefault(row["env_id"], row)

    feats, idx, logp_old, returns, env_index = [], [], [], [], []
    finals = []
    for env_id in sorted(decisions):
        rows = decisions[env_id]
        tr = trace.get(env_id)
        if tr is None:
            continue
        final_x = float(tr.get("course_x") or rows[-1]["course_x"])
        died = bool(tr.get("fallen") or tr.get("fell_into_gap") or tr.get("out_of_bounds"))
        R = episode_reward(torch.tensor(final_x), torch.tensor(died))
        finals.append(final_x)
        for r in rows:
            feats.append(r["features"])
            idx.append(r["index"])
            logp_old.append(r["logp"])
            returns.append(float(R))
            env_index.append(env_id)

    if not feats:
        raise SystemExit("no usable decisions")

    X = torch.tensor(feats, dtype=torch.float32)
    I = torch.tensor(idx, dtype=torch.long)
    Lold = torch.tensor(logp_old, dtype=torch.float32)
    Ret = torch.tensor(returns, dtype=torch.float32)

    policy = MetaSelector()
    policy.load_state_dict(torch.load(ckpt_in, map_location="cpu")["model"])
    value = Value()

    # fit the baseline to the sparse episode return
    vopt = torch.optim.Adam(value.parameters(), lr=5e-3)
    for _ in range(300):
        vopt.zero_grad()
        loss = torch.nn.functional.mse_loss(value(X), Ret)
        loss.backward()
        vopt.step()

    with torch.no_grad():
        adv = Ret - value(X)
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
        loss = -surr.mean() - 0.01 * ent
        loss.backward()
        opt.step()
        last = loss.item()

    torch.save({"model": policy.state_dict()}, ckpt_out)
    print(f"PPO episodes={len(finals)} decisions={len(feats)} mean_return={Ret.mean():.2f} "
          f"mean_final_x={sum(finals)/len(finals):.2f} loss={last:.3f}")
    first = sorted(decisions)[0]
    runs = usage_trajectory([r["index"] for r in decisions[first]], [f"e{i}" for i in range(8)])
    print("usage_trajectory(env %d): %s" % (first, runs[:6]))


if __name__ == "__main__":
    main(*sys.argv[1:5])
