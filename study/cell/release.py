"""Open the gripper and back the arm off once the cell accepts a part. Only used for videos."""

from __future__ import annotations

import torch

OPEN = 0.02          # m per finger
OPEN_TICKS = 9       # wait this long for the fingers before moving the arm
LIFT = 0.12          # m straight up
STEP = 0.02          # m, FORGE's limit on how far the target leads the arm


class Release:
    def __init__(self, num_envs, device="cpu"):
        self.age = torch.full((num_envs,), -1, dtype=torch.long, device=device)   # ticks since letting go; -1 = holding
        self.pos0 = torch.zeros(num_envs, 3, device=device)
        self.quat0 = torch.zeros(num_envs, 4, device=device)

    def reset(self, ids):
        self.age[ids] = -1

    @property
    def active(self):
        return self.age >= 0

    def step(self, accept, pos, quat):
        """Once per policy tick. accept: envs whose part the cell just accepted."""
        start = accept & ~self.active
        self.pos0 = torch.where(start[:, None], pos, self.pos0)
        self.quat0 = torch.where(start[:, None], quat, self.quat0)
        self.age = torch.where(start | self.active, self.age + 1, self.age)

    def targets(self, pos, want_pos, want_quat):
        """Fingertip pose and finger opening to command, given what the policy asked for."""
        goal = self.pos0.clone()
        goal[:, 2] += LIFT * (self.age >= OPEN_TICKS).float()
        goal = pos + (goal - pos).clamp(-STEP, STEP)
        on = self.active[:, None]
        return (torch.where(on, goal, want_pos), torch.where(on, self.quat0, want_quat),
                torch.where(on, OPEN, 0.0))
