import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")

from tensordict import TensorDict  # noqa: E402

from study.policy import ChunkMLP, Normalizer  # noqa: E402
from study.residual import (  # noqa: E402
    BasePolicy,
    ResidualActor,
    ResidualEnv,
    load_residual,
    stack_progress,
)
from study.train_rl import train  # noqa: E402

S = 0.0468
START = np.array([[0.0, 0.0, S / 2], [0.1, 0.0, S / 2], [0.2, 0.0, S / 2]])
# env 1 stacks: cube_2 lifted, cube_2 on cube_1, cube_3 lifted, cube_3 on cube_2, then success
STACK = [
    {1: [0.1, 0.0, S / 2 + 0.05]},
    {1: [0.0, 0.0, S / 2 + S]},
    {2: [0.2, 0.0, S / 2 + 0.05]},
    {2: [0.0, 0.0, S / 2 + 2 * S]},
]
REWARD = {"bonus": 4.0, "lift": 0.03, "xy_tol": 0.02, "z_tol": 0.01}


class FakeSim:
    """Env 0 lifts cube_2 and drops it again, then times out. Env 1 runs STACK and succeeds. Others idle."""

    def __init__(self, n=3, max_steps=8):
        self.num_envs, self.max_steps, self.device = n, max_steps, "cpu"
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.actions = []

    def _read(self):
        state = np.zeros((self.num_envs, 16))
        state[:, 12] = 1.0
        cubes = np.zeros((self.num_envs, 3, 7))
        cubes[..., :3] = self.pos
        cubes[..., 3] = 1.0
        return state, cubes.reshape(self.num_envs, 21)

    def reset(self, seed):
        self.pos = np.repeat(START[None], self.num_envs, 0)
        self.episode_length_buf[:] = 0
        return self._read()

    def step(self, action):
        self.actions.append(action.clone())
        self.episode_length_buf += 1
        t = self.episode_length_buf.numpy()
        if t[0] == 2:
            self.pos[0, 1, 2] += 0.05
        if t[0] == 4:
            self.pos[0, 1, 2] -= 0.05
        if t[1] <= len(STACK):
            for cube, p in STACK[t[1] - 1].items():
                self.pos[1, cube] = p
        ok = torch.zeros(self.num_envs, dtype=torch.bool)
        ok[1] = bool(t[1] == len(STACK) + 1)
        time_out = torch.as_tensor(t >= self.max_steps) & ~ok
        done = ok | time_out
        ids = torch.nonzero(done).flatten().numpy()
        self.pos[ids] = START
        self.episode_length_buf[ids] = 0
        state, cubes = self._read()
        return state, cubes, done, time_out, ok, ids


@pytest.fixture
def base_ckpt(tmp_path):
    torch.manual_seed(0)
    model = ChunkMLP(37, 7, history=2, horizon=4, hidden=32, layers=1)
    path = tmp_path / "policy.pt"
    torch.save({
        "arch": {"state_dim": 37, "action_dim": 7, "history": 2, "horizon": 4, "hidden": 32, "layers": 1, "dropout": 0.1},
        "model": model.state_dict(),
        "state_norm": Normalizer(np.zeros(37), np.ones(37)).to_dict(),
        "action_norm": Normalizer(np.zeros(7), np.full(7, 0.02)).to_dict(),
        "config": {"execution": "ensemble", "ensemble_m": 0.01},
        "gripper_index": 6,
    }, path)
    return path


def progress(pos):
    pos = torch.as_tensor(np.asarray(pos), dtype=torch.float32)[None]
    return float(stack_progress(pos, torch.as_tensor(START[None, :, 2], dtype=torch.float32), S)[0])


def test_progress_stages():
    assert progress(START) == 0
    pos = START.copy()
    for k, stage in enumerate(STACK, 1):
        for cube, p in stage.items():
            pos[cube] = p
        assert progress(pos) == k
    # cube_3 on cube_2 doesn't count while cube_2 isn't on cube_1
    pos = START.copy()
    pos[2] = START[1] + [0, 0, S]
    assert progress(pos) == 1   # only "cube_3 lifted"


def test_shaping_sums_to_the_bonus(base_ckpt):
    sim = FakeSim()
    base = BasePolicy(base_ckpt, sim.num_envs, sim.max_steps, residual_scale=0.5)
    env = ResidualEnv(sim, base, REWARD, gamma=1.0, seed=0, cube_size=S)
    total = torch.zeros(sim.num_envs)
    for _ in range(sim.max_steps):
        _, r, done, _ = env.step(torch.zeros(sim.num_envs, env.num_actions))
        total += r
    # env 0 lifted and dropped a cube, then timed out: nothing. Env 1 got the bonus, then went three
    # stages into its next episode, which isn't over, so it holds those stages' shaping for now
    assert float(env.phi[1]) == 3
    assert total.tolist() == pytest.approx([0.0, REWARD["bonus"] + 3, 0.0])


def test_success_only_reward(base_ckpt):
    sim = FakeSim()
    base = BasePolicy(base_ckpt, sim.num_envs, sim.max_steps, residual_scale=0.5)
    env = ResidualEnv(sim, base, {**REWARD, "shaping": False}, gamma=0.99, seed=0, cube_size=S)
    rewards = torch.stack([env.step(torch.zeros(sim.num_envs, env.num_actions))[1] for _ in range(sim.max_steps)])
    assert rewards.sum(0).tolist() == [0.0, REWARD["bonus"], 0.0]
    assert rewards[len(STACK), 1] == REWARD["bonus"]


def test_zero_residual_is_the_base_policy(base_ckpt):
    sim = FakeSim()
    base = BasePolicy(base_ckpt, sim.num_envs, sim.max_steps, residual_scale=0.5)
    env = ResidualEnv(sim, base, REWARD, gamma=0.99, seed=0, cube_size=S)
    obs = env.get_observations()
    actor = ResidualActor(obs, {"actor": ["policy"]}, "actor", env.num_actions, hidden_dims=[16, 16])
    first_base = env.base_action.clone()
    env.step(actor(obs))
    assert torch.equal(sim.actions[0], first_base)
    # and the residual only ever touches the arm, within its bound
    a = base.combine(first_base, torch.full((sim.num_envs, 6), 5.0))
    assert torch.equal(a[:, 6], first_base[:, 6])
    assert torch.allclose(a[:, :6] - first_base[:, :6], base.scale.expand(sim.num_envs, 6))


def test_random_start_lengths_reach_the_time_input(base_ckpt):
    sim = FakeSim()
    base = BasePolicy(base_ckpt, sim.num_envs, sim.max_steps, residual_scale=0.5)
    env = ResidualEnv(sim, base, REWARD, gamma=0.99, seed=0, cube_size=S)
    env.episode_length_buf = torch.tensor([0, 3, 7])
    assert sim.episode_length_buf.tolist() == [0, 3, 7]
    assert base.t.tolist() == [0, 3, 7]


def test_train_and_reload(base_ckpt, tmp_path):
    cfg = yaml.safe_load(Path("configs/train_rl.yaml").read_text())
    cfg.update(updates_per_checkpoint=1, checkpoints=2, critic_warmup_updates=1)
    cfg["rsl_rl"]["num_steps_per_env"] = 8
    for m in ("actor", "critic"):
        cfg["rsl_rl"][m]["hidden_dims"] = [16, 16]
    torch.manual_seed(0)
    sim = FakeSim()
    base = BasePolicy(base_ckpt, sim.num_envs, sim.max_steps, cfg["residual_scale"])
    env = ResidualEnv(sim, base, cfg["reward"], cfg["rsl_rl"]["algorithm"]["gamma"], seed=0, cube_size=S)
    out = tmp_path / "run"
    summary = train(env, cfg, out, "cpu", base_path=base_ckpt, seed=0)

    assert summary["checkpoints"] == ["ckpt_1.pt", "ckpt_2.pt", "ckpt_3.pt"]
    assert summary["env_steps"] == 3 * 8 * sim.num_envs
    assert not list(out.glob("model_*.pt"))
    tags = {json.loads(line)["tag"] for line in (out / "train_log.jsonl").read_text().splitlines()}
    assert "Train/mean_reward" in tags

    actor, run, ck = load_residual(out / "ckpt_3.pt")
    assert ck["updates"] == 3 and run["num_actions"] == 6
    obs = torch.randn(5, run["obs_dim"])
    saved = torch.load(out / "ckpt_3.pt", weights_only=False)["actor"]
    fresh = ResidualActor(TensorDict({"policy": obs}, batch_size=[5]), {"actor": ["policy"]}, "actor", 6,
                          hidden_dims=[16, 16], activation="elu", obs_normalization=True,
                          distribution_cfg=cfg["rsl_rl"]["actor"]["distribution_cfg"])
    fresh.load_state_dict(saved)
    fresh.eval()
    td = TensorDict({"policy": obs}, batch_size=[5])
    assert torch.allclose(actor(td), fresh(td))


def test_warmup_leaves_the_actor_alone(base_ckpt, tmp_path):
    cfg = yaml.safe_load(Path("configs/train_rl.yaml").read_text())
    cfg.update(updates_per_checkpoint=1, checkpoints=1, critic_warmup_updates=2)
    cfg["rsl_rl"]["num_steps_per_env"] = 8
    sim = FakeSim()
    base = BasePolicy(base_ckpt, sim.num_envs, sim.max_steps, cfg["residual_scale"])
    env = ResidualEnv(sim, base, cfg["reward"], 0.99, seed=0, cube_size=S)
    summary = train(env, cfg, tmp_path / "w", "cpu")
    assert summary["checkpoints"] == ["ckpt_2.pt", "ckpt_3.pt"]
    actor, run, _ = load_residual(tmp_path / "w" / "ckpt_2.pt")
    obs = TensorDict({"policy": torch.randn(4, run["obs_dim"])}, batch_size=[4])
    assert torch.count_nonzero(actor(obs)) == 0   # still exactly the base policy
