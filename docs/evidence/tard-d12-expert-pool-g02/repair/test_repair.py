"""Plain-assert tests for the stage-2 teacher-repair package.

Run with:  python test_repair.py     (no pytest needed)
"""

import torch

from action_repair import (ShortHorizonPredictor, build_candidates, score_candidates,
                           select, shared_representation)
from mask import (apply_mask, apply_mask_with_confidence, build_mask, contact_keep,
                  region_keep, relief_coords)
from oracle import TeacherRepairOracle
from router import HysteresisRouter, predict_footfalls, region_scores


def test_footfall_prediction():
    foot = torch.tensor([[[0.0, 0.0], [0.0, 0.2], [0.0, -0.2], [0.0, -0.4]]])
    contact = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    velocity = torch.tensor([[0.5, 0.0]])
    hip = torch.zeros_like(foot)
    swing_left = torch.tensor([[0.0, 0.1, 0.1, 0.1]])
    stance = torch.tensor([0.2])
    landing = predict_footfalls(foot, contact.bool(), velocity, hip, swing_left, stance)
    assert torch.allclose(landing[0, 0], foot[0, 0]), "stance foot must keep its position"
    assert landing[0, 1, 0] > foot[0, 1, 0], "swing foot must move forward"


def test_region_scores_and_hysteresis():
    regions = torch.tensor([[0.0, 1.0], [1.0, 2.0]])
    forward = torch.tensor([[1.0, 0.0]])
    landing = torch.tensor([[[1.5, 0.0], [1.5, 0.1], [1.5, -0.1], [1.5, -0.2]]])
    scores = region_scores(landing, regions, forward)
    assert scores.shape == (1, 2)
    assert scores[0, 1] > scores[0, 0], "landings inside region 1 must score higher there"

    router = HysteresisRouter(1, 2, margin=0.05, min_dwell=3)
    weak = torch.tensor([[0.50, 0.52]])
    for _ in range(4):
        index, switched = router.step(weak)
    assert int(index) == 0 and not bool(switched), "gain below margin must not switch"

    strong = torch.tensor([[0.10, 0.90]])
    switched_any = False
    for _ in range(4):
        index, switched = router.step(strong)
        switched_any = switched_any or bool(switched)
    assert switched_any and int(index) == 1, "clear gain after dwell must switch"


def test_mask_union_and_repair():
    cells = relief_coords(rows=4, cols=4)
    cells_course = torch.full((1, cells.shape[0]), 5.0)
    region = torch.tensor([[4.0, 6.0]])
    # put the feet on a cell centre so the contact neighbourhood is not empty
    foot = torch.tensor([[[3.0, -0.8], [3.0, 0.8], [1.8, -0.8], [1.8, 0.8]]])
    landing = foot.clone()
    keep_region = region_keep(cells_course, region)
    keep_contact = contact_keep(cells, foot, landing, radius=0.2)
    assert int(keep_region.sum()) > 0 and int(keep_contact.sum()) > 0

    mask = build_mask(cells_course, cells, foot, landing, region, radius=0.2)
    assert torch.equal(mask > 0, (keep_region | keep_contact)), "mask must be the union"

    values = torch.arange(mask.shape[1], dtype=torch.float32)[None, :] + 1.0
    repaired = apply_mask(values, mask)
    assert torch.allclose(repaired[mask > 0], values[mask > 0]), "kept cells must not change"
    outside = mask == 0
    if bool(outside.any()):
        assert torch.allclose(repaired[outside], repaired[outside][0]), "outside uses one reference"

    confidence = torch.ones_like(values)
    _, repaired_conf = apply_mask_with_confidence(values, confidence, mask)
    assert float(repaired_conf[outside].sum()) == 0.0, "outside cells lose confidence"


def test_candidates_and_limb_split():
    experts = torch.arange(2 * 2 * 12, dtype=torch.float32).reshape(2, 2, 12)
    candidates, labels = build_candidates(experts)
    assert candidates.shape == (2, 4, 12), candidates.shape
    assert labels == ["expert0", "expert1", "front0_rear1", "front1_rear0"]
    assert torch.equal(candidates[:, 2, 0:6], experts[:, 0, 0:6]), "front half from expert 0"
    assert torch.equal(candidates[:, 2, 6:12], experts[:, 1, 6:12]), "rear half from expert 1"


def test_scoring_prefers_progress_and_penalises_jerk():
    predicted = torch.zeros(1, 2, 8)
    predicted[0, 0, 6] = 0.5   # more forward progress
    predicted[0, 1, 6] = 0.1
    actions = torch.zeros(1, 2, 12)
    actions[0, 1, 0] = 2.0     # large deviation from the previous action
    previous = torch.zeros(1, 12)
    scores = score_candidates(predicted, actions, previous)
    assert scores[0, 0] > scores[0, 1], "progress without jerk must win"

    chosen, index = select(actions, scores)
    assert int(index) == 0 and torch.equal(chosen, actions[:, 0])


def test_shared_representation_shape():
    contact = torch.ones(1, 4)
    landing = torch.zeros(1, 4, 2)
    foot_z = torch.zeros(1, 4)
    margin = torch.zeros(1)
    scores = torch.zeros(1, 5)
    shared = shared_representation(contact, landing, foot_z, margin, scores)
    assert shared.shape == (1, 4 + 8 + 4 + 1 + 5), shared.shape


def test_oracle_is_honest_about_predictor():
    regions = torch.tensor([[0.0, 5.0], [5.0, 10.0]])
    oracle = TeacherRepairOracle(regions, num_envs=1)
    assert oracle.action_repair_active is False, "an unfitted predictor must not claim repair"

    experts = torch.zeros(1, 2, 12)
    experts[0, 1, :] = 1.0
    route_scores = torch.tensor([[0.2, 0.8]])
    state = torch.zeros(1, 24)
    previous = torch.zeros(1, 12)
    contact = torch.ones(1, 4)
    landing = torch.zeros(1, 4, 2)
    foot_z = torch.zeros(1, 4)
    margin = torch.zeros(1)

    action, info = oracle.choose_action(experts, route_scores, state, previous,
                                        contact, landing, foot_z, margin)
    assert info["action_repair_active"] is False
    assert torch.allclose(action, experts[:, 1]), "fallback forwards the top expert"

    oracle.predictor.fitted.fill_(True)
    action, info = oracle.choose_action(experts, route_scores, state, previous,
                                        contact, landing, foot_z, margin)
    assert info["action_repair_active"] is True
    assert action.shape == (1, 12)
    assert "shared" in info and info["shared"].shape[0] == 1


def test_hazard_shifts_preference_to_support():
    # candidate 0: more progress, no support; candidate 1: less progress, full support
    predicted = torch.zeros(1, 2, 8)
    predicted[0, 0, 6] = 0.6     # progress
    predicted[0, 1, 7] = 1.0     # support
    actions = torch.zeros(1, 2, 12)
    previous = torch.zeros(1, 12)

    open_score = score_candidates(predicted, actions, previous)
    assert open_score[0, 0] > open_score[0, 1], "on open ground progress wins"

    hazard = torch.ones(1)
    hazard_score = score_candidates(predicted, actions, previous, hazard=hazard)
    assert hazard_score[0, 1] > hazard_score[0, 0], "near a void support must win"


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed")


if __name__ == "__main__":
    main()
