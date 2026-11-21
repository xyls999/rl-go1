"""Train the learned candidate selector.

Two phases, exactly as requested: inject the current best parameters first, then
back-propagate "travel as far as possible" through the frozen predictor.

Phase 1  imitation  - fit the MLP to reproduce the hand-written rule ranking.
Phase 2  listwise   - treat the horizon objective as the teacher signal and
                      train the selector to rank candidates by it, using real
                      states from the logged rollouts.
"""

import json
import sys

import torch

from action_repair import ShortHorizonPredictor
from selector import LearnedSelector, candidate_features, horizon_objective, imitate_rule

CONTACT_N = 1.0
HAZARD_LEVELS = (0.0, 1.0)


def state_rows(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        contact = [1.0 if f > CONTACT_N else 0.0 for f in row["foot_force_z"]]
        foot_z = [row["foot_pos_w"][3 * i + 2] for i in range(4)]
        action = row["previous_action"]
        norm = sum(a * a for a in action) ** 0.5
        rows.append(contact + foot_z + row["projected_gravity_b"] + row["root_lin_vel_b"]
                    + row["root_ang_vel_b"] + [norm] + action[:6])
    return torch.tensor(rows, dtype=torch.float32)


def main(trace_path, predictor_path, out_path, imitate_steps=1500, rank_steps=1500,
         batch=192, lr=2e-3):
    predictor = ShortHorizonPredictor()
    predictor.load_state_dict(torch.load(predictor_path, map_location="cpu")["model"])
    predictor.eval()
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)

    selector = LearnedSelector()
    imitation_loss = imitate_rule(selector, steps=imitate_steps)
    print(f"IMITATE loss={imitation_loss:.4f}")

    states = state_rows(trace_path)
    print(f"STATES {states.shape[0]} x {states.shape[1]}")

    opt = torch.optim.Adam(selector.parameters(), lr=lr)
    for step in range(1, rank_steps + 1):
        index = torch.randint(0, states.shape[0], (batch,))
        state = states[index]
        previous = state[:, -6:]
        previous_full = torch.cat((previous, torch.zeros(batch, 6)), dim=-1)
        noise = torch.randn(batch, 4, 12) * 0.5
        candidates = previous_full[:, None, :] + noise
        hazard = torch.tensor(HAZARD_LEVELS)[torch.randint(0, 2, (batch,))]

        with torch.no_grad():
            predicted = torch.stack(
                [predictor.rollout(state, candidates[:, i]) for i in range(4)], dim=1)
            target = horizon_objective(candidates, predicted, previous_full, hazard)
            target = target / target.std(dim=-1, keepdim=True).clamp_min(1e-6)

        feats = candidate_features(state, candidates, predicted, hazard)
        scores = selector(feats)
        logp = torch.log_softmax(scores, dim=-1)
        loss = -(torch.softmax(target, dim=-1).detach() * logp).sum(-1).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 300 == 0:
            print(f"step {step:4d} rank_loss={loss.item():.4f}")

    selector.trained.fill_(True)
    torch.save({"model": selector.state_dict(), "features": 45}, out_path)
    print("SAVED", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
