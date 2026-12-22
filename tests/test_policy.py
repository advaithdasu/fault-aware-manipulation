import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from study.policy import ChunkRunner, Normalizer, windows  # noqa: E402

EXAMPLE = Path(__file__).parent.parent / "examples" / "tiny_dataset"


def test_windows_pad_at_edges():
    s = np.arange(5, dtype=float)[:, None]
    a = 10 + np.arange(5, dtype=float)[:, None]
    obs, act = windows(s, a, history=2, horizon=3)
    assert obs[0, :, 0].tolist() == [0, 0]
    assert obs[3, :, 0].tolist() == [2, 3]
    assert act[3, :, 0].tolist() == [13, 14, 14]


class Fixed(torch.nn.Module):
    """Predicts chunk[j] = 100 * call_index + j, so each call is identifiable."""

    def __init__(self, horizon=4):
        super().__init__()
        self.horizon, self.history, self.action_dim = horizon, 1, 1
        self.calls = 0

    def forward(self, obs):
        out = 100.0 * self.calls + torch.arange(self.horizon, dtype=torch.float32)
        self.calls += 1
        return out.view(1, self.horizon, 1).repeat(obs.shape[0], 1, 1)


def identity():
    return Normalizer([0.0], [1.0])


def test_first_action_execution():
    r = ChunkRunner(Fixed(), identity(), identity(), n_envs=1, execution="first")
    assert [r.act(np.zeros((1, 1)))[0, 0] for _ in range(3)] == [0.0, 100.0, 200.0]


def test_temporal_ensemble_weights_older_chunks_more():
    m = 0.5
    r = ChunkRunner(Fixed(horizon=4), identity(), identity(), n_envs=1, execution="ensemble", m=m)
    outs = [r.act(np.zeros((1, 1)))[0, 0] for _ in range(3)]
    assert outs[0] == 0.0
    # step 1: chunk 0 says 1 (older), chunk 1 says 100
    w_old, w_new = 1.0, np.exp(-m)
    assert outs[1] == pytest.approx((1 * w_old + 100 * w_new) / (w_old + w_new))
    # step 2: chunks 0, 1, 2 say 2, 101, 200
    w = np.array([1.0, np.exp(-m), np.exp(-2 * m)])
    assert outs[2] == pytest.approx((w * [2, 101, 200]).sum() / w.sum())


def test_reset_clears_one_env():
    r = ChunkRunner(Fixed(horizon=4), identity(), identity(), n_envs=2, execution="ensemble")
    r.act(np.zeros((2, 1)))
    r.reset([1])
    out = r.act(np.zeros((2, 1)))
    assert out[1, 0] == 100.0
    assert out[0, 0] != 100.0


def test_train_smoke(tmp_path):
    from study.train_state import load_policy, train

    cfg = {"history": 2, "horizon": 4, "hidden": 64, "layers": 2, "dropout": 0.0, "epochs": 3,
           "batch_size": 128, "lr": 1e-3, "weight_decay": 0.0}
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": list(range(12)), "val": [12, 13, 14, 15]}))
    s = train(EXAMPLE, EXAMPLE, split, cfg, seed=0, out=tmp_path / "run", device="cpu")
    assert s["episodes"] == 16 and s["final_val_l1"] is not None
    model, sn, an, ck = load_policy(tmp_path / "run" / "policy.pt")
    r = ChunkRunner(model, sn, an, n_envs=3, gripper_index=ck["gripper_index"])
    a = r.act(np.zeros((3, ck["arch"]["state_dim"]), np.float32))
    assert a.shape == (3, 7) and set(np.unique(a[:, 6])) <= {-1.0, 1.0}


def test_training_is_seeded(tmp_path):
    from study.train_state import train

    cfg = {"history": 2, "horizon": 4, "hidden": 32, "layers": 1, "dropout": 0.0, "epochs": 2,
           "batch_size": 256, "lr": 1e-3, "weight_decay": 0.0}
    a = train(EXAMPLE, None, None, cfg, seed=5, out=tmp_path / "a", device="cpu")
    b = train(EXAMPLE, None, None, cfg, seed=5, out=tmp_path / "b", device="cpu")
    assert a["final_train_l1"] == b["final_train_l1"]
