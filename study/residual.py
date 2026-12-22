"""Tier 2: a PPO residual on top of a frozen Tier 1 policy.

A small MLP adds a bounded correction to the arm part of the base policy's action. Its last layer
starts at zero, so training starts from the base policy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.utils.log_writer import LogWriter
from tensordict import TensorDict

from study.policy import ChunkRunner
from study.train_state import load_policy

ORDER = ((1, 0), (2, 1))   # same as the expert: cube_2 onto cube_1, then cube_3 onto cube_2


def stack_progress(cube_pos, start_z, size, lift=0.03, xy_tol=0.02, z_tol=0.01, order=ORDER):
    """Stages done so far, 0-4: each top cube lifted, then placed (only counts if the cube below is placed)."""
    phi = torch.zeros(cube_pos.shape[0], device=cube_pos.device)
    below_ok = torch.ones(cube_pos.shape[0], dtype=torch.bool, device=cube_pos.device)
    for top, bottom in order:
        lifted = cube_pos[:, top, 2] - start_z[:, top] > lift
        dxy = (cube_pos[:, top, :2] - cube_pos[:, bottom, :2]).norm(dim=-1)
        dz = cube_pos[:, top, 2] - cube_pos[:, bottom, 2]
        on = below_ok & (dxy < xy_tol) & ((dz - size).abs() < z_tol)
        phi += lifted.float() + on.float()
        below_ok = on
    return phi


def cube_positions(cubes: np.ndarray, device) -> torch.Tensor:
    return torch.as_tensor(cubes.reshape(len(cubes), -1, 7)[:, :, :3], dtype=torch.float32, device=device)


class BasePolicy:
    """A frozen Tier 1 policy plus what the residual needs: its observation and how actions combine."""

    def __init__(self, path, n_envs, max_steps, residual_scale, device="cpu"):
        model, sn, an, ck = load_policy(path, device=device)
        cfg = ck["config"]
        self.runner = ChunkRunner(model, sn, an, n_envs, device=device, execution=cfg.get("execution", "ensemble"),
                                  m=cfg.get("ensemble_m", 0.01), gripper_index=ck["gripper_index"])
        self.state_dim = ck["arch"]["state_dim"]
        self.arm = [i for i in range(ck["arch"]["action_dim"]) if i != ck["gripper_index"]]
        self.an = an
        self.scale = torch.as_tensor(residual_scale * an.std[self.arm], dtype=torch.float32, device=device)
        self.t = np.zeros(n_envs)
        self.max_steps = max_steps
        self.device = device

    def reset(self, env_ids=None):
        self.runner.reset(env_ids)
        self.t[slice(None) if env_ids is None else env_ids] = 0

    def observe(self, state, cubes):
        """Advance the base policy one tick. Returns (residual observation, base action)."""
        x = np.concatenate([state, cubes], 1) if self.state_dim == state.shape[1] + cubes.shape[1] else state
        a = self.runner.act(x)
        obs = np.concatenate([state, cubes, self.an(a), (self.t / self.max_steps)[:, None]], 1)
        self.t += 1
        return tuple(torch.as_tensor(np.asarray(v, np.float32), device=self.device) for v in (obs, a))

    def combine(self, base_action, residual):
        a = base_action.clone()
        a[:, self.arm] += self.scale * residual.clamp(-1.0, 1.0)
        return a


class ResidualEnv(VecEnv):
    """rsl_rl's view of the task: actions are residuals, the base policy runs inside step()."""

    def __init__(self, sim, base: BasePolicy, reward: dict, gamma: float, seed: int, cube_size: float):
        self.sim, self.base, self.rcfg, self.gamma, self.size = sim, base, reward, gamma, cube_size
        self.num_envs = sim.num_envs
        self.num_actions = len(base.arm)
        self.max_episode_length = sim.max_steps
        self.device = sim.device
        self.cfg = {"reward": reward, "gamma": gamma, "seed": seed, "cube_size": cube_size}
        state, cubes = sim.reset(seed)
        base.reset()
        pos = cube_positions(cubes, self.device)
        self.start_z = pos[:, :, 2].clone()
        self.phi = self._progress(pos)
        self.obs, self.base_action = base.observe(state, cubes)

    @property
    def episode_length_buf(self):
        return self.sim.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        # rsl_rl randomizes this at the start; keep the time input in step
        self.sim.episode_length_buf = value
        self.base.t = value.cpu().numpy().astype(float)

    def _progress(self, pos):
        r = self.rcfg
        return stack_progress(pos, self.start_z, self.size, r["lift"], r["xy_tol"], r["z_tol"])

    def get_observations(self):
        return TensorDict({"policy": self.obs}, batch_size=[self.num_envs])

    def step(self, residual):
        action = self.base.combine(self.base_action, residual.to(self.device))
        state, cubes, done, time_out, ok, ids = self.sim.step(action)
        pos = cube_positions(cubes, self.device)
        # potential is 0 after a termination and unchanged on a time-out, which isn't a real end
        phi_next = torch.where(done, torch.zeros_like(self.phi), self._progress(pos))
        phi_next = torch.where(time_out, self.phi, phi_next)
        reward = self.rcfg["bonus"] * ok.float()
        if self.rcfg.get("shaping", True):
            reward = reward + self.gamma * phi_next - self.phi

        extras = {"time_outs": time_out}
        if len(ids):
            extras["log"] = {"/success": ok[done].float(), "/stages_at_end": self.phi[done]}
            self.base.reset(ids)
            idx = torch.as_tensor(ids, device=self.device)
            self.start_z[idx] = pos[idx, :, 2]
        self.phi = self._progress(pos)
        self.obs, self.base_action = self.base.observe(state, cubes)
        return self.get_observations(), reward, done.long(), extras


class ResidualActor(MLPModel):
    """rsl_rl's MLP actor with the output layer zeroed, so the first policy is the base policy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        last = [m for m in self.mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)


class JsonlWriter(LogWriter):
    """Training curves as plain JSON lines (runs/rl/<run>/train_log.jsonl)."""

    def __init__(self, log_dir):
        self.f = open(Path(log_dir) / "train_log.jsonl", "a")

    def add_scalar(self, tag, scalar_value, global_step):
        v = float(scalar_value.item() if hasattr(scalar_value, "item") else scalar_value)
        self.f.write(json.dumps({"it": int(global_step), "tag": tag, "value": v}) + "\n")
        self.f.flush()

    def stop(self):
        self.f.flush()


def load_residual(path, device="cpu"):
    """Rebuild a saved residual actor. The run's rl_config.json sits next to the checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    run = json.loads((Path(path).parent / "rl_config.json").read_text())
    acfg = dict(run["config"]["rsl_rl"]["actor"])
    acfg.pop("class_name")
    dummy = TensorDict({"policy": torch.zeros(1, run["obs_dim"])}, batch_size=[1])
    actor = ResidualActor(dummy, {"actor": ["policy"]}, "actor", run["num_actions"], **acfg).to(device)
    actor.load_state_dict(ck["actor"])
    return actor.eval(), run, ck
