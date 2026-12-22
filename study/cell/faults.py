"""Faults in an assembly cell, applied while a policy runs.

Each env gets its faults at the start of an episode: a random one in training, fixed ones in
evaluation. env.py calls command() on what the policy sends and observe() on what it sees.
Plain torch, so it can be tested without Isaac.
"""

from __future__ import annotations

import math

import torch

KINDS = ("act_lag", "act_drop", "ft_offset", "ft_stale", "pose_lag", "fixture_offset")
INTEGER = {"act_lag", "pose_lag"}
STALL_KEEP = 0.8   # a stalled F/T reading stays stalled with this probability, so stalls last ~5 ticks


class CellFaults:
    def __init__(self, num_envs, pose_slice, force_slice, max_lag=16, device="cpu", seed=0):
        self.n, self.device, self.max_lag = num_envs, device, max_lag
        self.pose, self.force = pose_slice, force_slice
        # own generator, so a fault never changes the layouts
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.levels = torch.zeros(num_envs, len(KINDS), device=device)   # 0 = fault absent
        self.sampler = None
        self.fixed = None
        self.act_buf = None
        self.obs_buf = None
        self.applied = None
        self.ft_bias = torch.zeros(num_envs, 3, device=device)
        self.ft_held = None
        self.stalled = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)

    def set_fixed(self, kind: str | dict | None, level: float = 0.0):
        """Every env gets the same faults from its next reset on (evaluation).

        `kind` is one fault name with `level`, or a {name: level} dict for several at once.
        """
        self.sampler = None
        spec = kind if isinstance(kind, dict) else ({kind: level} if kind else {})
        self.fixed = torch.zeros(len(KINDS), device=self.device)
        for k, v in spec.items():
            self.fixed[KINDS.index(k)] = float(v)

    def set_random(self, clean_frac: float, ranges: dict[str, tuple[float, float]]):
        """Each episode draws one fault uniformly from `ranges` (training), or none."""
        self.fixed = None
        self.sampler = (clean_frac, [(KINDS.index(k), lo, hi) for k, (lo, hi) in ranges.items()])

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _draw(self, ids):
        k = len(ids)
        self.levels[ids] = 0.0
        if self.fixed is not None:
            self.levels[ids] = self.fixed
            return
        if self.sampler is None:
            return
        clean_frac, opts = self.sampler
        pick = torch.randint(len(opts), (k,), generator=self.gen, device=self.device)
        kinds = torch.tensor([o[0] for o in opts], device=self.device)[pick]
        lo = torch.tensor([o[1] for o in opts], device=self.device)[pick]
        hi = torch.tensor([o[2] for o in opts], device=self.device)[pick]
        lvl = lo + (hi - lo) * self._rand(k)
        integer = torch.tensor([KINDS[o[0]] in INTEGER for o in opts], device=self.device)[pick]
        lvl = torch.where(integer, torch.round(lvl), lvl)
        clean = self._rand(k) < clean_frac
        self.levels[ids, kinds] = torch.where(clean, 0.0, lvl)

    def level(self, name):
        return self.levels[:, KINDS.index(name)]

    def reset(self, ids):
        ids = torch.as_tensor(ids, device=self.device)
        self._draw(ids)
        d = torch.randn(len(ids), 3, generator=self.gen, device=self.device)
        d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-9)
        mag = self.level("ft_offset")[ids]
        self.ft_bias[ids] = d * mag[:, None]
        self.stalled[ids] = False
        self.fresh[ids] = True

    def prime(self, ids, act0):
        """Fill the delay buffers with the episode's first command."""
        ids = torch.as_tensor(ids, device=self.device)
        if self.act_buf is None:
            self.act_buf = act0.new_zeros(self.max_lag + 1, self.n, act0.shape[1])
            self.applied = act0.new_zeros(self.n, act0.shape[1])
        self.act_buf[:, ids] = act0[ids]
        self.applied[ids] = act0[ids]

    def fixture(self, ids):
        """Socket-position error (m) for these envs, in a random horizontal direction."""
        ids = torch.as_tensor(ids, device=self.device)
        theta = 2 * math.pi * self._rand(len(ids))
        mm = self.level("fixture_offset")[ids]
        return torch.stack([torch.cos(theta), torch.sin(theta), torch.zeros_like(theta)], 1) * mm[:, None] * 1e-3

    def command(self, act):
        """The target the controller acts on, given what the policy side just sent."""
        self.act_buf = torch.roll(self.act_buf, 1, dims=0)
        self.act_buf[0] = act
        lag = self.level("act_lag").long().clamp(0, self.max_lag)
        out = self.act_buf[lag, torch.arange(self.n, device=self.device)]
        drop = self._rand(self.n) < self.level("act_drop")
        out = torch.where(drop[:, None], self.applied, out)
        self.applied = out.clone()
        return out

    def observe(self, obs):
        obs = obs.clone()
        f = self.force
        obs[:, f] += self.ft_bias
        if self.ft_held is None:
            self.ft_held = obs[:, f].clone()
        # stale F/T: a two-state chain whose long-run stalled fraction is the level
        p = self.level("ft_stale").clamp(0, 0.99)
        start = (1 - STALL_KEEP) * p / (1 - p)
        u = self._rand(self.n)
        self.stalled = torch.where(self.stalled, u < STALL_KEEP, u < start) & ~self.fresh
        obs[:, f] = torch.where(self.stalled[:, None], self.ft_held, obs[:, f])
        self.ft_held = obs[:, f].clone()
        # pose lag: the pose estimate is k ticks old; force is not
        if self.obs_buf is None:
            self.obs_buf = obs.new_zeros(self.max_lag + 1, self.n, self.pose.stop - self.pose.start)
        cur = obs[:, self.pose]
        self.obs_buf[:, self.fresh] = cur[self.fresh]
        self.obs_buf = torch.roll(self.obs_buf, 1, dims=0)
        self.obs_buf[0] = cur
        lag = self.level("pose_lag").long().clamp(0, self.max_lag)
        obs[:, self.pose] = self.obs_buf[lag, torch.arange(self.n, device=self.device)]
        self.fresh[:] = False
        return obs
