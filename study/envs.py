"""Isaac Lab setup and state reading for the stacking task.

Call launch() before importing anything else from Isaac Lab.
"""

from __future__ import annotations

import importlib
import os

import numpy as np
import torch

ARM = [f"panda_joint{i}" for i in range(1, 8)]
FINGERS = ["panda_finger_joint1", "panda_finger_joint2"]
STATE_NAMES = ARM + FINGERS + ["ee_x", "ee_y", "ee_z", "ee_qw", "ee_qx", "ee_qy", "ee_qz"]
ACTION_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
CUBES = ["cube_1", "cube_2", "cube_3"]
ENV_STATE_NAMES = [f"{c}_{k}" for c in CUBES for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
TASK_MODULES = ["isaaclab_tasks", "isaaclab_contrib", "isaaclab_contrib.tasks", "isaaclab_mimic.envs"]

_app = None
QUAT_XYZW = True
# with cameras on, each episode starts with this many unlogged ticks, because the first frames after a
# reset still show the old scene
SETTLE_TICKS = 2


def launch(headless=True, cameras=False, device="cuda:0"):
    global _app
    if _app is None:
        from isaaclab.app import AppLauncher

        # machine-specific Kit flags
        kit_args = os.environ.get("RDD_KIT_ARGS", "")
        _app = AppLauncher(headless=headless, enable_cameras=cameras, device=device, kit_args=kit_args).app
        _detect_quat_order()
    return _app


def _detect_quat_order():
    global QUAT_XYZW
    import isaaclab.utils.math as m

    z = torch.zeros(1)
    QUAT_XYZW = bool(m.quat_from_euler_xyz(z, z, z)[0, 3] > 0.5)


def _register_tasks():
    loaded = []
    for m in TASK_MODULES:
        try:
            importlib.import_module(m)
            loaded.append(m)
        except ImportError:
            pass
    return loaded


def discover_task_ids(must=("Franka",)) -> list[str]:
    import gymnasium as gym

    _register_tasks()
    return sorted(k for k in gym.registry if all(s in k for s in must))


def pick_task(prefer=("Stack", "IK-Rel"), visuomotor=False) -> str:
    ids = discover_task_ids()
    hits = [i for i in ids if all(p in i for p in prefer) and ("Visuomotor" in i) == visuomotor and "Mimic" not in i and "Blueprint" not in i]
    if not hits:
        raise RuntimeError(f"no Franka task matching {prefer}; registered Franka tasks: {ids}")
    return min(hits, key=len)


def make_env(task: str, num_envs: int, seed: int, device="cuda:0", episode_length_s=None, edit_cfg=None):
    import gymnasium as gym
    from isaaclab_tasks.utils import parse_env_cfg

    _register_tasks()
    cfg = parse_env_cfg(task, device=device, num_envs=num_envs)
    cfg.seed = seed
    if episode_length_s is not None:
        cfg.episode_length_s = episode_length_s
    if edit_cfg is not None:
        edit_cfg(cfg)
    env = gym.make(task, cfg=cfg)
    return env


def rates(env) -> dict:
    u = env.unwrapped
    physics_dt = float(u.cfg.sim.dt)
    decimation = int(u.cfg.decimation)
    policy_dt = physics_dt * decimation
    return {
        "physics_dt": physics_dt,
        "decimation": decimation,
        "policy_dt": policy_dt,
        "fps": 1.0 / policy_dt,
        "episode_length_s": float(u.cfg.episode_length_s),
        "max_steps": int(u.max_episode_length),
    }


def action_scales(env) -> dict:
    """Read the IK-Rel position/rotation scale from the action term, falling back to 1."""
    try:
        term = env.unwrapped.action_manager.get_term("arm_action")
        scale = term.cfg.scale
        if isinstance(scale, (int, float)):
            return {"pos_scale": float(scale), "rot_scale": float(scale)}
        scale = list(scale)
        return {"pos_scale": float(scale[0]), "rot_scale": float(scale[3])}
    except Exception:
        return {}


def _t(x):
    # Isaac Lab 3 wraps sim buffers in ProxyArray
    return x.torch if hasattr(x, "torch") else x


def _wxyz(q):
    # Isaac Lab 3 stores quaternions as (x, y, z, w); everything here uses (w, x, y, z)
    return q[..., [3, 0, 1, 2]] if QUAT_XYZW else q


def privileged(env) -> dict:
    """Ground-truth poses for the scripted expert, in each env's local frame."""
    u = env.unwrapped
    origin = _t(u.scene.env_origins)
    ee = u.scene["ee_frame"].data
    robot = u.scene["robot"]
    fingers = [robot.joint_names.index(f) for f in FINGERS]
    cube_pos = torch.stack([_t(u.scene[c].data.root_pos_w) - origin for c in CUBES], 1)
    cube_quat = torch.stack([_wxyz(_t(u.scene[c].data.root_quat_w)) for c in CUBES], 1)
    return {
        "ee_pos": _t(ee.target_pos_w)[:, 0] - origin,
        "ee_quat": _wxyz(_t(ee.target_quat_w)[:, 0]),
        "cube_pos": cube_pos,
        "cube_quat": cube_quat,
        "gripper_width": _t(robot.data.joint_pos)[:, fingers].sum(-1),
    }


class StateReader:
    """Builds the logged state vectors. Keeps quaternion signs continuous per env, so a flip between
    q and -q never shows up as a jump."""

    def __init__(self):
        self.last = None

    def reset(self, env_ids=None):
        if self.last is not None:
            ids = slice(None) if env_ids is None else env_ids
            self.last[ids] = np.nan

    def _continuous(self, q):
        if self.last is None:
            self.last = np.full(q.shape, np.nan, np.float64)
        prev_ok = ~np.isnan(self.last[..., 0])
        flip = prev_ok & ((q * np.nan_to_num(self.last)).sum(-1) < 0)
        q = np.where(flip[..., None], -q, q)
        # start each episode with the largest component positive (w is near 0 when pointing down)
        fresh = ~prev_ok
        big = np.take_along_axis(q, np.abs(q).argmax(-1)[..., None], -1)[..., 0]
        q = np.where((fresh & (big < 0))[..., None], -q, q)
        self.last = q.copy()
        return q

    def read(self, env):
        u = env.unwrapped
        robot = u.scene["robot"]
        idx = [robot.joint_names.index(j) for j in ARM + FINGERS]
        p = privileged(env)
        joints = _t(robot.data.joint_pos)[:, idx].cpu().numpy().astype(np.float64)
        quats = torch.cat([p["ee_quat"][:, None], p["cube_quat"]], 1).cpu().numpy().astype(np.float64)
        quats = self._continuous(quats)
        ee = np.concatenate([p["ee_pos"].cpu().numpy(), quats[:, 0]], 1)
        state = np.concatenate([joints, ee], 1)
        cubes = np.concatenate([p["cube_pos"].cpu().numpy(), quats[:, 1:]], 2).reshape(len(state), -1)
        return state, cubes


def refresh(env):
    """Update kinematics and sensors after a reset; otherwise the first tick shows the old episode."""
    from isaaclab.sensors import Camera, TiledCamera

    u = env.unwrapped
    u.sim.forward()
    cams = [s for s in u.scene.sensors.values() if isinstance(s, (Camera, TiledCamera))]
    if cams:
        for _ in range(max(1, int(getattr(u.cfg, "num_rerenders_on_reset", 1)))):
            u.sim.render()
    for s in u.scene.sensors.values():
        s.update(0.0, force_recompute=True)


def hold_action(n, device):
    a = torch.zeros(n, len(ACTION_NAMES), device=device)
    a[:, -1] = 1.0   # gripper open
    return a


def success(env) -> torch.Tensor:
    tm = env.unwrapped.termination_manager
    if "success" in tm.active_terms:
        return tm.get_term("success").bool()
    raise RuntimeError("task has no 'success' termination term")


def time_out(env) -> torch.Tensor:
    tm = env.unwrapped.termination_manager
    return tm.get_term("time_out").bool() if "time_out" in tm.active_terms else torch.zeros(env.unwrapped.num_envs, dtype=torch.bool)


def camera_names(env) -> list[str]:
    from isaaclab.sensors import Camera, TiledCamera

    scene = env.unwrapped.scene
    return [k for k, s in scene.sensors.items() if isinstance(s, (Camera, TiledCamera))]


def frames(env, names) -> dict:
    out = {}
    for k in names:
        rgb = _t(env.unwrapped.scene[k].data.output["rgb"])[..., :3]
        if rgb.dtype != torch.uint8:
            rgb = (rgb.clamp(0, 1) * 255).to(torch.uint8) if rgb.is_floating_point() else rgb.to(torch.uint8)
        out[k.replace("_cam", "").replace("table", "front")] = rgb.cpu().numpy()
    return out


class Sim:
    """The env for the RL wrapper, with the same state format and reset handling as collection."""

    def __init__(self, env):
        self.env = env
        u = env.unwrapped
        self.num_envs = u.num_envs
        self.device = u.device
        self.max_steps = int(u.max_episode_length)
        self.reader = StateReader()

    @property
    def episode_length_buf(self):
        return self.env.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.unwrapped.episode_length_buf = value

    def reset(self, seed):
        self.env.reset(seed=seed)
        refresh(self.env)
        self.reader.reset()
        return self.reader.read(self.env)

    def step(self, action):
        """Returns state, cubes (numpy, after any auto-reset), and done, time_out, success (bool tensors), reset ids."""
        _, _, terminated, truncated, _ = self.env.step(action)
        ok = success(self.env)
        done = terminated | truncated
        ids = torch.nonzero(done).flatten().cpu().numpy()
        if len(ids):
            self.reader.reset(ids)
            refresh(self.env)
        state, cubes = self.reader.read(self.env)
        return state, cubes, done, truncated & ~terminated, ok & done, ids


def dark_floor(cfg, color=(0.05, 0.05, 0.06), size=2000.0):
    """A plain dark ground plane for videos."""
    cfg.scene.plane.spawn.color = color
    cfg.scene.plane.spawn.size = (size, size)


class FieldCamera:
    """One free camera, for videos. Isaac Lab's camera sensors need one per env, so this uses Replicator."""

    def __init__(self, eye, target, width=1280, height=720):
        import omni.replicator.core as rep

        cam = rep.create.camera(position=tuple(map(float, eye)), look_at=tuple(map(float, target)),
                                focal_length=24.0, clipping_range=(0.1, 500.0))
        self.product = rep.create.render_product(cam, (width, height))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach([self.product])

    def grab(self, env):
        import omni.kit.app

        # forward() pushes the physics state to the renderer; the app update renders without stepping
        env.unwrapped.sim.forward()
        omni.kit.app.get_app().update()
        data = np.asarray(self.rgb.get_data())
        return data[..., :3].copy() if data.size else None


def grid_extent(env):
    """Centre and side length of the env grid, from the env origins."""
    o = _t(env.unwrapped.scene.env_origins).cpu().numpy()
    return o.mean(0), float(max(np.ptp(o[:, 0]), np.ptp(o[:, 1]), 1.0))
