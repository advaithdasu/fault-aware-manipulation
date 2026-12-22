"""Peck search for a socket that isn't where the cell thinks it is.

The policy works relative to the cell's estimate of the socket position. When the peg stalls on top
of the socket, the cell lifts it and moves the estimate to the next point on a small ring, so the
policy tries again there. Dragging the peg in a spiral doesn't work on this controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

IDLE, PROBING, FOUND = 0, 1, 2


@dataclass
class SearchCfg:
    stall_ticks: int = 30         # ticks without progress before the first probe
    retry_ticks: int = 10         # same, for later probes
    stall_speed: float = 0.0003   # m/tick; slower than this counts as stalled
    min_height: float = 0.026     # m, fingertip above the socket; lower than this the peg is partly in
    radius: float = 0.005         # m, ring of probe points
    points: int = 6
    lift: float = 0.012           # m to lift between probes
    lift_ticks: int = 8
    drop: float = 0.003           # m below the stall height that counts as the peg going in


class SocketSearch:
    def __init__(self, num_envs, cfg: SearchCfg | None = None, device="cpu"):
        self.cfg = cfg or SearchCfg()
        self.n, self.device = num_envs, device
        c = self.cfg
        # alternate sides of the ring
        order = [0, 3, 1, 4, 2, 5] if c.points == 6 else list(range(c.points))
        ang = torch.tensor([2 * math.pi * i / c.points for i in order], device=device)
        self.ring = torch.stack([torch.cos(ang), torch.sin(ang)], 1) * c.radius
        self.mode = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.still = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.z_prev = torch.full((num_envs,), float("nan"), device=device)
        self.z_stall = torch.zeros(num_envs, device=device)
        self.probe = torch.zeros(num_envs, dtype=torch.long, device=device)    # probes started
        self.lifted = torch.zeros(num_envs, dtype=torch.long, device=device)   # ticks left raised
        self.offset = torch.zeros(num_envs, 2, device=device)                  # estimate minus the first one

    def reset(self, ids):
        ids = torch.as_tensor(ids, device=self.device)
        self.mode[ids] = IDLE
        self.still[ids] = 0
        self.z_prev[ids] = float("nan")
        self.probe[ids] = 0
        self.lifted[ids] = 0
        self.offset[ids] = 0.0

    def lifting(self):
        """Envs the cell is lifting this tick, and the height to lift to (m above the socket top)."""
        return self.lifted > 0, self.z_stall + self.cfg.lift

    def step(self, z):
        """z: fingertip height above the estimated socket (m). Returns the change to the estimate, (n, 3)."""
        c = self.cfg
        self.lifted = (self.lifted - 1).clamp_min(0)
        stalled = ((z - self.z_prev).abs() < c.stall_speed) & (z > c.min_height) & (self.lifted == 0)
        self.still = torch.where(stalled, self.still + 1, torch.zeros_like(self.still))
        self.z_prev = z.clone()

        went_in = (self.mode == PROBING) & (z < self.z_stall - c.drop) & (self.lifted == 0)
        self.mode = torch.where(went_in, FOUND, self.mode)

        wait = torch.where(self.mode == IDLE, c.stall_ticks, c.retry_ticks)
        hop = (self.mode != FOUND) & (self.still >= wait)
        self.z_stall = torch.where(hop & (self.mode == IDLE), z, self.z_stall)
        self.mode = torch.where(hop, PROBING, self.mode)
        new = torch.where(hop[:, None], self.ring[self.probe % c.points], self.offset)
        self.probe = torch.where(hop, self.probe + 1, self.probe)
        self.still = torch.where(hop, torch.zeros_like(self.still), self.still)
        self.lifted = torch.where(hop, torch.full_like(self.lifted, c.lift_ticks), self.lifted)
        delta = torch.zeros(self.n, 3, device=self.device)
        delta[:, :2] = new - self.offset
        self.offset = new
        return delta
