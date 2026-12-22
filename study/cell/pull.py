"""Pull test for the connector.

When the policy says the plug is in, the cell pulls up on it for a second. A latched plug barely
moves and passes. If it comes up, the policy gets the arm back to push again, up to `tries` pulls.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

WAIT, PULLING, PASSED = 0, 1, 2


@dataclass
class PullCfg:
    threshold: float = 0.9      # success prediction that starts a pull
    ticks: int = 15             # pull length, 1 s
    lift: float = 0.02          # m above the start height to pull to
    max_rise: float = 0.003     # m; rising less than this passes
    cooldown: int = 10          # ticks the policy gets to push again after a failed pull
    tries: int = 3
    last_start: int = 149       # last tick a pull can start (10 s)


class PullTest:
    def __init__(self, num_envs, cfg: PullCfg | None = None, device="cpu"):
        self.cfg = cfg or PullCfg()
        self.n, self.device = num_envs, device

        def zeros(dtype=torch.long):
            return torch.zeros(num_envs, dtype=dtype, device=device)

        self.mode, self.left, self.cool, self.pulls = zeros(), zeros(), zeros(), zeros()
        self.z0 = zeros(torch.float)
        self.pass_tick = zeros() - 1
        self.passed_latched = zeros(torch.bool)
        self.t = 0

    def reset(self, ids):
        ids = torch.as_tensor(ids, device=self.device)
        for buf in (self.mode, self.left, self.cool, self.pulls):
            buf[ids] = 0
        self.pass_tick[ids] = -1
        self.passed_latched[ids] = False
        self.t = 0

    def step(self, pred, z, latched):
        """One policy tick. z is the fingertip height; latched is the truth and is only recorded.

        Returns (envs the cell is pulling, height to pull to).
        """
        c = self.cfg
        self.cool = (self.cool - 1).clamp_min(0)
        start = ((self.mode == WAIT) & (pred > c.threshold) & (self.cool == 0) & (self.pulls < c.tries)
                 & (self.t <= c.last_start))
        self.z0 = torch.where(start, z, self.z0)
        self.left = torch.where(start, torch.full_like(self.left, c.ticks), self.left)
        self.pulls = self.pulls + start.long()
        self.mode = torch.where(start, PULLING, self.mode)

        done = (self.mode == PULLING) & (self.left == 0)
        held = done & (z - self.z0 < c.max_rise)
        self.mode = torch.where(held, PASSED, torch.where(done, WAIT, self.mode))
        self.cool = torch.where(done & ~held, torch.full_like(self.cool, c.cooldown), self.cool)
        self.pass_tick = torch.where(held, self.t, self.pass_tick)
        self.passed_latched |= held & latched
        self.left = (self.left - 1).clamp_min(0)
        self.t += 1
        return self.mode == PULLING, self.z0 + c.lift

    def observe(self):
        """Pulling now, last pull came out, part passed, share of pulls used."""
        waiting = self.mode == WAIT
        return torch.stack([(self.mode == PULLING).float(), (waiting & (self.pulls > 0)).float(),
                            (self.mode == PASSED).float(), self.pulls / self.cfg.tries], dim=1)


PULL_OBS = 4   # width of PullTest.observe()


class PullReward:
    """Reward for training with the pull test.

    A pull moves even a latched plug a little, which FORGE's reward would punish, so the reward is
    held at its last value during a pull and after a pass. Passing latched adds `bonus`, a pull that
    comes out costs `fail_cost`.
    """

    def __init__(self, num_envs, bonus, fail_cost, device="cpu"):
        self.bonus, self.fail_cost = bonus, fail_cost
        self.held = torch.zeros(num_envs, device=device)
        self.prev = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, ids):
        self.held[ids] = 0.0
        self.prev[ids] = WAIT

    def step(self, rew, pull):
        self.held = torch.where(pull.mode == WAIT, rew, self.held)
        passed = (pull.mode == PASSED) & (self.prev != PASSED) & pull.passed_latched
        failed = (pull.mode == WAIT) & (self.prev == PULLING)
        self.prev = pull.mode.clone()
        return self.held + self.bonus * passed.float() - self.fail_cost * failed.float()


def pull_stats(pulls, pass_tick, passed_latched):
    """Shares of finished episodes: good parts passed, escapes, and recovery after a failed pull."""
    passed = pass_tick >= 0
    good = passed & passed_latched
    failed = pulls - passed.long() > 0
    n = int(failed.sum())
    return {"good": float(good.float().mean()), "escape": float((passed & ~passed_latched).float().mean()),
            "pulls": float(pulls.float().mean()), "failed_pull": float(failed.float().mean()),
            "recovery": float(good[failed].float().mean()) if n else None, "n_failed": n}
