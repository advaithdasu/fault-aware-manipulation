import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")

from rsl_rl.models import RNNModel
from tensordict import TensorDict

from study.cell.train import widen


def models(extra):
    obs = TensorDict({"policy": torch.randn(4, 6), "pull": torch.randn(4, 3)}, batch_size=[4])
    groups = {"actor": ["policy", "pull"] if extra else ["policy"]}
    actor, critic = (RNNModel(obs, groups, "actor", 2, hidden_dims=[8], obs_normalization=True,
                              rnn_hidden_dim=8, rnn_num_layers=2) for _ in range(2))
    return actor, critic, torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=1e-3), obs


def test_widened_policy_acts_the_same_and_can_learn_the_new_inputs():
    a0, c0, opt0, obs = models(extra=False)
    a0.update_normalization(obs)
    (a0(obs).square().sum() + c0(obs).square().sum()).backward()
    opt0.step()
    a0.reset()
    want = a0(obs)
    ck = {"actor_state_dict": a0.state_dict(), "critic_state_dict": c0.state_dict(),
          "optimizer_state_dict": opt0.state_dict()}

    a1, c1, opt1, _ = models(extra=True)
    widen(ck, a1, c1, opt1)
    a1.load_state_dict(ck["actor_state_dict"])
    c1.load_state_dict(ck["critic_state_dict"])
    opt1.load_state_dict(ck["optimizer_state_dict"])
    got = a1(obs)
    assert torch.allclose(got, want, atol=1e-6)

    opt1.zero_grad()
    (got.square().sum() + c1(obs).square().sum()).backward()
    opt1.step()
    w = a1.rnn.rnn.weight_ih_l0
    assert w.shape[1] == 9 and w[:, 6:].abs().sum() > 0


def test_widen_refuses_a_different_network():
    a0, c0, opt0, _ = models(extra=True)
    ck = {"actor_state_dict": a0.state_dict(), "critic_state_dict": c0.state_dict(),
          "optimizer_state_dict": opt0.state_dict()}
    a1, c1, opt1, _ = models(extra=False)
    with pytest.raises(ValueError):
        widen(ck, a1, c1, opt1)
