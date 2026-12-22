"""FORGE assembly tasks with cell faults, plus per-episode outcomes.

Call study.envs.launch() first.
"""

from __future__ import annotations

from pathlib import Path

import torch

from study.cell.faults import CellFaults
from study.cell.pull import PASSED, PULL_OBS, pull_stats

TASKS = {
    "peg": "IsaacContrib-Forge-PegInsert-Direct",
    "gear": "IsaacContrib-Forge-GearMesh-Direct",
    "connector": "IsaacContrib-Forge-PegInsert-Direct",   # peg task with the connector parts swapped in
}
POSE_FIELDS = ("fingertip_pos_rel_fixed", "fingertip_quat", "ee_linvel", "ee_angvel")
PRED_THRESHOLDS = (0.5, 0.7, 0.9)
HOME_JOINTS = [0.00871, -0.10368, -0.00794, -1.49139, -0.00083, 1.38774, 0.0]   # Factory's IK fallback pose
PLUG_WEIGHT = 0.019 * 9.81   # N

# The sealed 2-pin connector (connector_assets.py). Grasp, seated pose, reward and success come from
# these dimensions through Factory's peg code.
CONNECTOR = {
    "header_height": 0.016,    # cavity depth
    "plug_height": 0.040,
    "grip_width": 0.010,
    "yaw_noise": 0.26,         # +-15 degrees of grip yaw at the start
    # The latch pushes back over the last 3-1 mm (up to `peak` N), then clicks. Pulling a latched plug
    # loads the hook, up to `hold` N. Real ones click at 20-40 N; this arm can only push about 6.
    "latch_start": 0.003,
    "latch_end": 0.001,
    "latch_peak": 3.0,
    "latch_hold": 15.0,
    "latch_hold_k": 2.0e4,
    "yaw_coef": 1.0,           # yaw reward weight; FORGE's keypoints lie on the axis and can't see yaw
}


def latch_force(dz, xy, latched, c=CONNECTOR):
    """Latch force on the plug (+ is out) and the new latch state.

    dz: height of the plug's front face over the cavity floor (m), xy: distance off the axis (m).
    """
    inside = xy < 0.002
    latched = latched | (inside & (dz < c["latch_end"]))
    frac = ((c["latch_start"] - dz) / (c["latch_start"] - c["latch_end"])).clamp(0.0, 1.0)
    ramp = inside & ~latched & (dz < c["latch_start"])
    f = torch.where(ramp, c["latch_peak"] * frac, torch.zeros_like(dz))
    pulled = latched & (dz > c["latch_end"])
    hold = (c["latch_hold_k"] * (dz - c["latch_end"])).clamp(max=c["latch_hold"])
    return torch.where(pulled, -hold, f), latched


def _squash(x, a, b):
    return 1.0 / (torch.exp(a * x) + b + torch.exp(-a * x))


def _yaw_of(quat):
    """Yaw of a body's x axis in the world (xyzw quaternions)."""
    from isaaclab.utils.math import quat_apply

    x = torch.zeros(quat.shape[0], 3, device=quat.device)
    x[:, 0] = 1.0
    v = quat_apply(quat, x)
    return torch.atan2(v[:, 1], v[:, 0])


def configure_connector(cfg):
    d = Path(__file__).resolve().parents[2] / "assets" / "connector"
    c, t = CONNECTOR, cfg.task
    t.fixed_asset_cfg.usd_path = t.fixed_asset.spawn.usd_path = str(d / "header.usd")
    t.held_asset_cfg.usd_path = t.held_asset.spawn.usd_path = str(d / "plug.usd")
    t.fixed_asset_cfg.height = c["header_height"]
    t.fixed_asset_cfg.diameter = 0.013
    t.fixed_asset_cfg.base_height = 0.0
    t.held_asset_cfg.height = c["plug_height"]
    t.held_asset_cfg.diameter = c["grip_width"]
    t.hand_init_orn_noise = [0.0, 0.0, c["yaw_noise"]]
    t.fixed_asset_init_orn_range_deg = 0.0
    return cfg


def _slices(order, dims):
    out, i = {}, 0
    for name in order:
        out[name] = slice(i, i + dims[name])
        i += dims[name]
    return out


def patch_forge():
    """Fix FORGE's Euler angles on Isaac Lab 3.

    The code expects [0, 2pi) but gets (-pi, pi], so a gripper pointing down slowly turns the wrong
    way round. The other port bug, in the observed quaternion, is fixed in _compute_intermediate_values.
    """
    import isaaclab_tasks.contrib.forge.forge_env as fe
    from isaaclab.utils.math import euler_xyz_from_quat

    if getattr(fe, "_rdd_patched", False):
        return
    fe.euler_xyz_from_quat = lambda q, wrap_to_2pi=True: euler_xyz_from_quat(q, wrap_to_2pi=True)
    fe._rdd_patched = True


def make(task="peg", num_envs=1024, seed=0, device="cuda:0", fault_seed=None, fix_port=True, episode_s=None):
    connector = task == "connector"
    import gymnasium as gym
    import isaaclab_tasks.contrib.forge  # noqa: F401  registers the tasks
    from isaaclab.utils.math import (
        axis_angle_from_quat,
        quat_conjugate,
        quat_from_angle_axis,
        quat_mul,
    )
    from isaaclab_tasks.contrib.forge.forge_env import ForgeEnv
    from isaaclab_tasks.contrib.forge.forge_env_cfg import OBS_DIM_CFG
    from isaaclab_tasks.utils import parse_env_cfg

    if fix_port:
        patch_forge()

    class CellEnv(ForgeEnv):
        def __init__(self, cfg, render_mode=None, **kw):
            self.faults = None
            self._quat_prev = None
            # set by the caller
            self.home_on_reset = False   # otherwise the start pose depends on the last episode
            self.search = None           # SocketSearch
            self.pull = None             # PullTest
            self.pull_reward = None      # PullReward
            self.release = None          # Release, for videos
            super().__init__(cfg, render_mode, **kw)
            self.latched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.latch_force = torch.zeros(self.num_envs, device=self.device)
            s = _slices(self.cfg.obs_order, OBS_DIM_CFG)
            pose = slice(s[POSE_FIELDS[0]].start, s[POSE_FIELDS[-1]].stop)
            self.faults = CellFaults(self.num_envs, pose, s["ft_force"], device=self.device,
                                     seed=seed + 1 if fault_seed is None else fault_seed)
            self._stats_reset(torch.arange(self.num_envs, device=self.device))
            self.episodes = []   # one dict of per-env tensors per finished episode

        def _stats_reset(self, ids):
            if not hasattr(self, "peak_force"):
                n = self.num_envs
                self.peak_force = torch.zeros(n, device=self.device)
                self.pred_tick = torch.full((len(PRED_THRESHOLDS), n), -1, dtype=torch.long, device=self.device)
                self.pred_ok = torch.zeros(len(PRED_THRESHOLDS), n, dtype=torch.bool, device=self.device)
                self.pred_latched = torch.zeros_like(self.pred_ok)
                self.first_success = torch.full((n,), -1, dtype=torch.long, device=self.device)
            self.peak_force[ids] = 0.0
            self.pred_tick[:, ids] = -1
            self.pred_ok[:, ids] = False
            self.pred_latched[:, ids] = False
            self.first_success[ids] = -1

        def _compute_intermediate_values(self, dt):
            super()._compute_intermediate_values(dt)
            if not fix_port:
                return
            # FORGE's noisy fingertip quaternion again, keeping the right components for xyzw order
            n = self.num_envs
            axis = torch.randn((n, 3), device=self.device)
            axis = axis / torch.linalg.norm(axis, dim=1, keepdim=True)
            angle = torch.randn(n, device=self.device) * (self.cfg.obs_rand.fingertip_rot_deg * torch.pi / 180)
            q = quat_mul(self.fingertip_midpoint_quat, quat_from_angle_axis(angle, axis))
            q[:, 2:4] = 0.0
            q = q * self.flip_quats.unsqueeze(-1)
            prev = q if self._quat_prev is None else self._quat_prev
            d = quat_mul(q, quat_conjugate(prev))
            d = d * torch.sign(d[:, 3]).unsqueeze(-1)
            self.ee_angvel_fd = axis_angle_from_quat(d) / dt
            self.ee_angvel_fd[:, 0:2] = 0.0
            self.noisy_fingertip_quat, self._quat_prev = q, q.clone()

        def _reset_idx(self, env_ids):
            self._quat_prev = None   # Factory resets every env together
            if self.release is not None:
                self.release.reset(env_ids)
            if connector:
                self.latched[env_ids] = False
                self.latch_force[env_ids] = 0.0
                self._push_latch_force()
            if self.faults is not None:
                self.faults.reset(env_ids)
            if self.search is not None:
                self.search.reset(env_ids)
            if self.pull is not None:
                self.pull.reset(env_ids)
            if self.pull_reward is not None:
                self.pull_reward.reset(env_ids)
            super()._reset_idx(env_ids)
            if self.faults is not None:
                self.faults.prime(env_ids, self.actions)
                self._stats_reset(env_ids)

        def randomize_initial_state(self, env_ids):
            if self.home_on_reset:
                self._set_franka_to_default_pose(joints=HOME_JOINTS, env_ids=env_ids)
            super().randomize_initial_state(env_ids)
            if self.faults is not None:
                self.init_fixed_pos_obs_noise[env_ids] += self.faults.fixture(env_ids)

        def _pre_physics_step(self, action):
            if self.search is not None:
                frame = self.fixed_pos_obs_frame + self.init_fixed_pos_obs_noise
                self.init_fixed_pos_obs_noise += self.search.step(self.fingertip_midpoint_pos[:, 2] - frame[:, 2])
            super()._pre_physics_step(action)
            if self.search is not None:
                # the cell lifts the peg between probes
                up, height = self.search.lifting()
                bound = self.cfg.ctrl.pos_action_bounds[2]
                self.actions[:, 2] = torch.where(up, (height / bound).clamp(-1, 1), self.actions[:, 2])
            if self.pull is not None:
                # the cell takes over the vertical command while it pulls
                frame = self.fixed_pos_obs_frame + self.init_fixed_pos_obs_noise
                pulling, height = self.pull.step((self.actions[:, 6] + 1) / 2, self.fingertip_midpoint_pos[:, 2],
                                                 self.latched)
                bound = self.cfg.ctrl.pos_action_bounds[2]
                self.actions[:, 2] = torch.where(pulling, ((height - frame[:, 2]) / bound).clamp(-1, 1),
                                                 self.actions[:, 2])
            if self.release is not None:
                # accept what held, or without a pull test whatever the policy calls done in its 10 s
                if self.pull is not None:
                    accept = self.pull.mode == PASSED
                else:
                    accept = ((self.actions[:, 6] + 1) / 2 > 0.9) & (self.episode_length_buf < 150)
                self.release.step(accept, self.fingertip_midpoint_pos, self.fingertip_midpoint_quat)
            self.cmd = self.actions.clone()   # what the policy side sent, for logs
            self._applied = self.faults.command(self.actions)

        def _apply_action(self):
            # only the controller sees the faulty command; the policy keeps its own history
            cmd, self.actions = self.actions, self._applied
            try:
                super()._apply_action()
            finally:
                self.actions = cmd
            if connector:
                self._latch()

        def generate_ctrl_signals(self, ctrl_target_fingertip_midpoint_pos, ctrl_target_fingertip_midpoint_quat,
                                  ctrl_target_gripper_dof_pos):
            pos, quat, grip = (ctrl_target_fingertip_midpoint_pos, ctrl_target_fingertip_midpoint_quat,
                               ctrl_target_gripper_dof_pos)
            if self.release is not None:
                pos, quat, grip = self.release.targets(self.fingertip_midpoint_pos, pos, quat)
            super().generate_ctrl_signals(pos, quat, grip)

        def plug_offset(self):
            """Plug height over the cavity floor, distance off the axis, and yaw error (mod 180 degrees)."""
            dz = self.held_pos[:, 2] - self.fixed_pos[:, 2]
            xy = torch.linalg.vector_norm(self.held_pos[:, :2] - self.fixed_pos[:, :2], dim=1)
            d = _yaw_of(self.held_quat) - _yaw_of(self.fixed_quat)
            return dz, xy, torch.remainder(d + torch.pi / 2, torch.pi) - torch.pi / 2

        def _latch(self):
            # runs every physics substep
            dz, xy, _ = self.plug_offset()
            self.latch_force, self.latched = latch_force(dz, xy, self.latched)
            if self.release is not None:
                # with nothing holding the plug, the ramp would throw it out of the header
                self.latch_force = torch.where(self.release.active, self.latch_force.clamp(max=0.0), self.latch_force)
            self._push_latch_force()

        def _push_latch_force(self):
            forces = torch.zeros(self.num_envs, 1, 3, device=self.device)
            forces[:, 0, 2] = self.latch_force
            if self.release is not None:   # Factory switches gravity off for the held part
                forces[:, 0, 2] -= PLUG_WEIGHT * self.release.active
            self._held_asset.permanent_wrench_composer.set_forces_and_torques_index(
                forces=forces, torques=torch.zeros_like(forces), is_global=True)

        def _get_observations(self):
            d = super()._get_observations()
            if self.faults is not None:
                d["policy"] = self.faults.observe(d["policy"])
            if connector:
                # separate groups, so policies trained without the pull test keep their inputs
                d["pull"] = (self.pull.observe() if self.pull is not None
                             else torch.zeros(self.num_envs, PULL_OBS, device=self.device))
                d["latch"] = self.latched.float().unsqueeze(1)
            return d

        def _peg_offset_from_seat(self):
            from isaaclab_tasks.contrib.factory import factory_utils as fu

            c = self.cfg_task
            held, _ = fu.get_held_base_pose(self.held_pos, self.held_quat, c.name, c.fixed_asset_cfg,
                                            self.num_envs, self.device)
            target, _ = fu.get_target_held_base_pose(self.fixed_pos, self.fixed_quat, c.name, c.fixed_asset_cfg,
                                                     self.num_envs, self.device)
            return held[:, 2] - target[:, 2], torch.linalg.vector_norm(held[:, :2] - target[:, :2], dim=1)

        def _get_rewards(self):
            rew = super()._get_rewards()
            if connector:
                _, _, yaw_err = self.plug_offset()
                rew = rew + CONNECTOR["yaw_coef"] * (_squash(yaw_err, 10.0, 2.0) + _squash(yaw_err, 40.0, 2.0))
                log = self.extras.setdefault("log", {})
                log["Metrics/yaw_err_deg"] = float(yaw_err.abs().mean()) * 180 / torch.pi
                log["Metrics/latched"] = float(self.latched.float().mean())
            check_rot = self.cfg_task.name == "nut_thread"
            ok = self._get_curr_successes(self.cfg_task.success_threshold, check_rot=check_rot)
            t = self.episode_length_buf
            force = torch.linalg.norm(self.force_sensor_smooth[:, 0:3], dim=1)
            self.peak_force = torch.maximum(self.peak_force, force)
            self.first_success = torch.where((self.first_success < 0) & ok, t, self.first_success)
            pred = (self.actions[:, 6] + 1) / 2
            # read each tick by evaluate.py --trace
            self.seated_now, self.pred_now = ok, pred
            # what the cell can measure: fingertip height over its socket estimate
            est = self.fixed_pos_obs_frame + self.init_fixed_pos_obs_noise
            self.cell_h_now = self.fingertip_midpoint_pos[:, 2] - est[:, 2]
            # and the truth: peg height over home, and distance off centre
            self.true_dz_now, self.true_xy_now = self._peg_offset_from_seat()
            for i, thr in enumerate(PRED_THRESHOLDS):
                first = (self.pred_tick[i] < 0) & (pred > thr)
                self.pred_tick[i] = torch.where(first, t, self.pred_tick[i])
                self.pred_ok[i] |= first & ok
                if connector:
                    self.pred_latched[i] |= first & self.latched
            log = self.extras.setdefault("log", {})
            for k, v in list(self.extras.items()):
                if k.startswith("logs_rew_"):   # FORGE's reward terms, for the training log
                    log[f"Reward/{k[9:]}"] = float(v)
            if bool(self.reset_buf.any()):
                ids = self.reset_buf.nonzero().squeeze(-1)
                self.episodes.append({
                    "success": ok[ids].cpu(),
                    "first_success": self.first_success[ids].cpu(),
                    "peak_force": self.peak_force[ids].cpu(),
                    "pred_tick": self.pred_tick[:, ids].cpu(),
                    "pred_ok": self.pred_ok[:, ids].cpu(),
                    "fault_levels": self.faults.levels[ids].cpu(),
                    **({"search_mode": self.search.mode[ids].cpu()} if self.search is not None else {}),
                    **({"latched": self.latched[ids].cpu(), "pred_latched": self.pred_latched[:, ids].cpu()}
                       if connector else {}),
                    **({"pass_tick": self.pull.pass_tick[ids].cpu(), "pulls": self.pull.pulls[ids].cpu(),
                        "passed_latched": self.pull.passed_latched[ids].cpu()} if self.pull is not None else {}),
                })
                log = self.extras.setdefault("log", {})
                log["Metrics/peak_force"] = self.peak_force[ids].mean().item()
                if self.pull is not None:
                    s = pull_stats(self.pull.pulls[ids], self.pull.pass_tick[ids], self.pull.passed_latched[ids])
                    log.update({f"Metrics/pull_{k}": v for k, v in s.items() if v is not None})
            if self.pull_reward is not None:
                rew = self.pull_reward.step(rew, self.pull)
            return rew

    cfg = parse_env_cfg(TASKS[task], device=device, num_envs=num_envs)
    if connector:
        configure_connector(cfg)
    cfg.seed = seed
    if episode_s:
        cfg.episode_length_s = episode_s
    name = f"Cell-{task}-v0"
    if name not in gym.registry:
        gym.register(id=name, entry_point=lambda cfg, render_mode=None, **kw: CellEnv(cfg, render_mode, **kw),
                     disable_env_checker=True)
    return gym.make(name, cfg=cfg)
