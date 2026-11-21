"""One REINFORCE update for the meta selector from a round's decision log."""
import json, sys, collections
import torch
sys.path.insert(0, "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/repair")
from meta_selector import MetaSelector, episode_reward, reinforce_loss, usage_trajectory

log_path, trace_path, ckpt_path, out_ckpt = sys.argv[1:5]

decisions = collections.defaultdict(list)
for line in open(log_path):
    row = json.loads(line)
    decisions[row["env_id"]].append(row)

trace = {}
for line in open(trace_path):
    row = json.loads(line)
    trace.setdefault(row["env_id"], row)

policy = MetaSelector()
policy.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model"])

logps, rewards, finals = [], [], []
for env_id in sorted(decisions):
    rows = decisions[env_id]
    tr = trace.get(env_id)
    if tr is None:
        continue
    final_x = float(tr.get("course_x") or rows[-1]["course_x"])
    died = bool(tr.get("fallen") or tr.get("fell_into_gap") or tr.get("out_of_bounds"))
    feats = torch.tensor([r["features"] for r in rows], dtype=torch.float32)
    idx = torch.tensor([r["index"] for r in rows], dtype=torch.long)
    # differentiable: these log-probs are what REINFORCE updates
    logp_now = torch.log_softmax(policy(feats), dim=-1).gather(1, idx[:, None]).squeeze(1)
    logps.append(logp_now.sum())
    rewards.append(episode_reward(torch.tensor(final_x), torch.tensor(died)))
    finals.append(final_x)

if not logps:
    raise SystemExit("no usable decisions")
R = torch.stack(rewards)
L = torch.stack(logps)
loss = reinforce_loss(L[:, None], R)
opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
opt.zero_grad(); loss.backward(); opt.step()
torch.save({"model": policy.state_dict()}, out_ckpt)
print(f"episodes={len(logps)} mean_reward={R.mean():.2f} mean_final_x={sum(finals)/len(finals):.2f} loss={loss.item():.3f}")
first = sorted(decisions)[0]
print("usage_trajectory(env %d):" % first)
for run in usage_trajectory([r["index"] for r in decisions[first]], [f"e{i}" for i in range(8)])[:10]:
    print("  ", run)
