"""Behaviour-cloning init for the meta selector.

Label = the rule's own preference: argmax over the 8 teacher route scores that
already live in the first 8 feature dims. No extra simulation needed.
"""
import glob
import json
import sys

import torch

sys.path.insert(0, "/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/repair")
from meta_selector import MetaSelector  # noqa: E402

out_ckpt = sys.argv[1]
paths = []
for pattern in sys.argv[2:]:
    paths.extend(sorted(glob.glob(pattern)))
if not paths:
    raise SystemExit("no decision logs")

feats = []
for path in paths:
    for line in open(path):
        feats.append(json.loads(line)["features"])
X = torch.tensor(feats, dtype=torch.float32)
labels = X[:, :8].argmax(dim=1)
print(f"BC samples={len(X)} label_hist={torch.bincount(labels, minlength=8).tolist()}")

torch.manual_seed(0)
policy = MetaSelector()
opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
loss_fn = torch.nn.CrossEntropyLoss()
for step in range(1500):
    opt.zero_grad()
    loss = loss_fn(policy(X), labels)
    loss.backward()
    opt.step()
acc = (policy(X).argmax(dim=1) == labels).float().mean().item()
torch.save({"model": policy.state_dict()}, out_ckpt)
print(f"BC done: loss={loss.item():.4f} train_acc={acc:.3f} -> {out_ckpt}")
