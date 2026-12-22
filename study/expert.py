"""Scripted stacking expert. Uses the true cube poses and outputs IK-Rel actions.

Quaternions are (w, x, y, z).
"""

from __future__ import annotations

import math

import torch

APPROACH, DESCEND, CLOSE, LIFT, CARRY, LOWER, OPEN, RETREAT, DONE = range(9)
OPEN_CMD, CLOSE_CMD = 1.0, -1.0


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def quat_conj(q):
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q.device)


def quat_to_axis_angle(q):
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    angle = 2 * torch.atan2(s, q[..., :1])
    return v / s * angle


def yaw_quat(yaw):
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], -1)


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class StackExpert:
    """Picks cube k+1 and places it on cube k, for each pair in `order`.

    obs is a dict of tensors: ee_pos (N, 3), ee_quat (N, 4), cube_pos (N, C, 3),
    cube_quat (N, C, 4), gripper_width (N,). Positions in a common frame.
    """

    def __init__(self, cfg: dict, n_envs: int, device="cpu"):
        self.cfg, self.n, self.device = cfg, n_envs, device
        self.order = cfg.get("order", [[1, 0], [2, 1]])
        self.phase = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.pair = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.timer = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.down = None
        self.grip = torch.full((n_envs,), OPEN_CMD, device=device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        self.phase[ids] = APPROACH
        self.pair[ids] = 0
        self.timer[ids] = 0
        self.grip[ids] = OPEN_CMD
        if self.down is not None:
            self.down[ids] = float("nan")

    @property
    def done(self):
        return self.phase == DONE

    def _targets(self, obs):
        c = self.cfg
        n = self.n
        idx = torch.arange(n, device=self.device)
        pairs = torch.tensor(self.order, device=self.device)[self.pair.clamp(max=len(self.order) - 1)]
        pick = obs["cube_pos"][idx, pairs[:, 0]]
        base = obs["cube_pos"][idx, pairs[:, 1]]
        pick_yaw = yaw_of(obs["cube_quat"][idx, pairs[:, 0]])
        base_yaw = yaw_of(obs["cube_quat"][idx, pairs[:, 1]])
        size = c["cube_size"]

        up = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        tgt = obs["ee_pos"].clone()
        yaw = torch.zeros(n, device=self.device)
        p = self.phase
        hover, grasp_dz = c["hover"], c["grasp_dz"]
        place_z = base[:, 2] + size + c["place_clearance"]

        m = (p == APPROACH)
        tgt[m] = pick[m] + up * hover
        yaw[m] = pick_yaw[m]
        m = (p == DESCEND) | (p == CLOSE)
        tgt[m] = pick[m] + up * grasp_dz
        yaw[m] = pick_yaw[m]
        m = (p == LIFT)
        tgt[m] = pick[m] * torch.tensor([1.0, 1.0, 0.0], device=self.device) + up * (place_z[m, None] + hover)
        yaw[m] = pick_yaw[m]
        m = (p == CARRY)
        tgt[m] = base[m] + up * (place_z[m, None] - base[m, 2:3] + hover)
        yaw[m] = base_yaw[m]
        m = (p == LOWER) | (p == OPEN)
        tgt[m] = base[m] + up * (place_z[m, None] - base[m, 2:3] + grasp_dz)
        yaw[m] = base_yaw[m]
        m = (p == RETREAT) | (p == DONE)
        tgt[m] = obs["ee_pos"][m] * torch.tensor([1.0, 1.0, 0.0], device=self.device) + up * (place_z[m, None] + hover)
        yaw[m] = yaw_of(obs["ee_quat"][m])
        return tgt, yaw

    def act(self, obs) -> torch.Tensor:
        c = self.cfg
        ee, q = obs["ee_pos"], obs["ee_quat"]
        if self.down is None:
            self.down = q.clone()
        fresh = torch.isnan(self.down[:, 0])
        self.down[fresh] = q[fresh]

        tgt, cube_yaw = self._targets(obs)
        err = tgt - ee
        dist = err.norm(dim=-1)

        # cubes look the same every 90 degrees, so turn the shortest way
        cur_yaw = yaw_of(q)
        dyaw = wrap(cube_yaw - cur_yaw)
        dyaw = dyaw - (math.pi / 2) * torch.round(dyaw / (math.pi / 2))
        q_target = quat_mul(yaw_quat(cur_yaw + dyaw - yaw_of(self.down)), self.down)
        rot_err = quat_to_axis_angle(quat_mul(q_target, quat_conj(q)))

        step = err * torch.clamp(c["max_step"] / dist.clamp_min(1e-9), max=c["gain"])[:, None]
        rot = rot_err * torch.clamp(c["max_rot_step"] / rot_err.norm(dim=-1, keepdim=True).clamp_min(1e-9), max=c["gain"])

        self._advance(dist, rot_err.norm(dim=-1), obs)

        hold = (self.phase == CLOSE) | (self.phase == OPEN) | (self.phase == DONE)
        step[hold] = 0.0
        rot[self.phase == DONE] = 0.0

        action = torch.cat([step / c["pos_scale"], rot / c["rot_scale"], self.grip[:, None]], dim=-1)
        return action.clamp(-c["action_clip"], c["action_clip"]) if c.get("action_clip") else action

    def _advance(self, dist, rot_dist, obs):
        c = self.cfg
        p = self.phase
        self.timer += 1
        near = dist < c["pos_tol"]
        aligned = rot_dist < c["rot_tol"]
        coarse = dist < c["pos_tol_coarse"]
        timeout = self.timer > c["phase_timeout"]

        nxt = p.clone()
        nxt[(p == APPROACH) & ((near & aligned) | (coarse & timeout))] = DESCEND
        nxt[(p == DESCEND) & (near | timeout)] = CLOSE
        nxt[(p == CLOSE) & (self.timer >= c["grip_ticks"])] = LIFT
        nxt[(p == LIFT) & (coarse | timeout)] = CARRY
        nxt[(p == CARRY) & ((near & aligned) | (coarse & timeout))] = LOWER
        nxt[(p == LOWER) & (near | timeout)] = OPEN
        nxt[(p == OPEN) & (self.timer >= c["grip_ticks"])] = RETREAT
        finished = (p == RETREAT) & (coarse | timeout)
        last = self.pair >= len(self.order) - 1
        nxt[finished & last] = DONE
        nxt[finished & ~last] = APPROACH
        self.pair[finished & ~last] += 1

        changed = nxt != p
        self.timer[changed] = 0
        self.phase = nxt
        self.grip[nxt == CLOSE] = CLOSE_CMD
        self.grip[nxt == OPEN] = OPEN_CMD
