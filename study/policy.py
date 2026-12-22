"""Tier 1 policy: an MLP over the last few states that predicts a chunk of actions."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class ChunkMLP(nn.Module):
    def __init__(self, state_dim, action_dim, history=2, horizon=8, hidden=512, layers=3, dropout=0.1):
        super().__init__()
        self.state_dim, self.action_dim, self.history, self.horizon = state_dim, action_dim, history, horizon
        dims = [state_dim * history] + [hidden] * layers
        blocks = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, action_dim * horizon)

    def forward(self, obs):  # obs: (B, history, state_dim), normalized
        z = self.body(obs.flatten(1))
        return self.head(z).view(-1, self.horizon, self.action_dim)


class Normalizer:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, np.float32)
        self.std = np.maximum(np.asarray(std, np.float32), 1e-6)

    def __call__(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mean"], d["std"])


def windows(state: np.ndarray, action: np.ndarray, history: int, horizon: int):
    """Training pairs from one episode: last `history` states -> next `horizon` actions, edges repeated."""
    T = len(state)
    idx_h = np.arange(T)[:, None] + np.arange(-history + 1, 1)[None, :]
    idx_a = np.arange(T)[:, None] + np.arange(horizon)[None, :]
    obs = state[np.clip(idx_h, 0, T - 1)]
    act = action[np.clip(idx_a, 0, T - 1)]
    return obs, act


class ChunkRunner:
    """Runs a ChunkMLP closed loop over a batch of environments.

    execution="ensemble" averages every chunk that covers the current step, oldest weighted most
    (as in ACT). execution="first" replans every step.
    """

    def __init__(self, model, state_norm, action_norm, n_envs, device="cpu", execution="ensemble", m=0.01, gripper_index=None):
        self.model = model.eval().to(device)
        self.sn, self.an = state_norm, action_norm
        self.n, self.device, self.execution, self.m = n_envs, device, execution, m
        self.H, self.h = model.horizon, model.history
        self.gripper_index = gripper_index
        self.hist = None
        self.t = np.zeros(n_envs, int)
        self.buf = np.zeros((n_envs, self.H, self.H, model.action_dim), np.float32)
        self.valid = np.zeros((n_envs, self.H, self.H), bool)

    def reset(self, env_ids=None):
        ids = np.arange(self.n) if env_ids is None else np.asarray(env_ids)
        self.t[ids] = 0
        self.valid[ids] = False
        if self.hist is not None:
            self.hist[ids] = np.nan

    @torch.no_grad()
    def act(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, np.float32)
        if self.hist is None:
            self.hist = np.full((self.n, self.h, state.shape[1]), np.nan, np.float32)
        fresh = np.isnan(self.hist[:, -1, 0])
        self.hist = np.roll(self.hist, -1, axis=1)
        self.hist[:, -1] = state
        self.hist[fresh] = state[fresh, None, :]

        obs = torch.from_numpy(self.sn(self.hist)).to(self.device)
        chunk = self.an.inverse(self.model(obs).cpu().numpy())

        if self.execution == "first":
            out = chunk[:, 0]
        else:
            # slot k holds the chunk predicted k steps ago; shift everyone by one step
            self.buf = np.roll(self.buf, 1, axis=1)
            self.valid = np.roll(self.valid, 1, axis=1)
            self.buf[:, 1:] = np.roll(self.buf[:, 1:], -1, axis=2)
            self.valid[:, 1:] = np.roll(self.valid[:, 1:], -1, axis=2)
            self.valid[:, 1:, -1] = False
            self.buf[:, 0], self.valid[:, 0] = chunk, True
            preds, ok = self.buf[:, :, 0], self.valid[:, :, 0]
            age = np.arange(self.H)[None, :]
            w = np.exp(-self.m * (self.H - 1 - age)) * ok
            out = (preds * w[..., None]).sum(1) / w.sum(1, keepdims=True)

        if self.gripper_index is not None:
            g = out[:, self.gripper_index]
            out[:, self.gripper_index] = np.where(g >= 0, 1.0, -1.0)
        self.t += 1
        return out
