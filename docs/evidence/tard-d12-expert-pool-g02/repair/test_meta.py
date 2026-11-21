"""Tests for the meta selector: commitment window, features, REINFORCE, usage."""
import torch

from meta_selector import (COMMIT_STEPS, EXPERTS, CommitWindow, MetaSelector,
                           build_features, episode_reward, reinforce_loss,
                           usage_trajectory)


def test_features_and_policy_shapes():
    n = 4
    feats = build_features(torch.rand(n, EXPERTS), torch.ones(n, 4), torch.zeros(n, 4),
                           torch.tensor([[0.0, 0.0, -1.0]] * n), torch.zeros(n, 3),
                           torch.zeros(n, 3), torch.zeros(n))
    assert feats.shape == (n, 26), feats.shape
    policy = MetaSelector()
    index, logp = policy.act(feats, generator=torch.Generator().manual_seed(0))
    assert index.shape == (n,) and logp.shape == (n,)
    assert int(index.min()) >= 0 and int(index.max()) < EXPERTS


def test_commit_window_holds_choice():
    window = CommitWindow(num_envs=1, steps=COMMIT_STEPS)
    assert bool(window.ready()[0]) is True          # first tick may decide
    window.commit(torch.tensor([3]), torch.tensor([True]))
    assert int(window.expert[0]) == 3
    for _ in range(COMMIT_STEPS - 1):
        window.tick()
        assert bool(window.ready()[0]) is False, "must stay committed inside the window"
    window.tick()
    assert bool(window.ready()[0]) is True, "must be free again after the window"


def test_reward_punishes_death_and_pays_progress():
    progress = torch.tensor([2.0, 2.0])
    died = torch.tensor([False, True])
    reward = episode_reward(progress, died)
    assert reward[0] > reward[1], "same progress with death must score lower"
    assert reward[0] > 2.0 and reward[1] < 2.0


def test_reinforce_loss_is_finite_and_has_grad():
    logps = torch.log_softmax(torch.randn(6, 4), dim=-1)
    reward = torch.tensor([1.0, -3.0, 2.0, -1.0, 0.5, -2.0])
    loss = reinforce_loss(logps, reward)
    assert torch.isfinite(loss)
    policy = MetaSelector()
    out = policy(torch.randn(6, 26)).log_softmax(-1)
    loss2 = reinforce_loss(out, reward)
    loss2.backward()
    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_usage_trajectory_run_lengths():
    names = [f"e{i}" for i in range(EXPERTS)]
    runs = usage_trajectory([1, 1, 1, 4, 4, 0], names)
    assert [r["expert"] for r in runs] == ["e1", "e4", "e0"]
    assert [r["decisions"] for r in runs] == [3, 2, 1]


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"\n{len(tests)} meta tests passed")


if __name__ == "__main__":
    main()
