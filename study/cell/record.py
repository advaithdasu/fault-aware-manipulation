"""Video of one or more policies side by side under the same fault.

    python -m study.cell.record --ckpt runs/cell/stock_s0/ckpt_200.pt runs/cell/aware_s0/ckpt_200.pt \
        --label "stock FORGE" "fault-aware" --fault ft_offset --level 5 --out videos/ft_offset_5.mp4

Each policy runs one episode from the same layouts. Every --env gets its own video, and the outcomes
are printed. --probe prints the outcomes without filming, to pick which layouts to film.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np


def _font(size):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def label(frame, text, sub, ok):
    from PIL import Image, ImageDraw

    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 58], fill=(20, 20, 22))
    d.text((14, 7), text, fill=(235, 235, 235), font=_font(19))
    d.text((14, 32), sub, fill=(120, 220, 140) if ok else (240, 120, 110), font=_font(16))
    return np.asarray(im)


class ViewCameras:
    """The close-up, the wide shot, or the wide shot with the close-up inset."""

    def __init__(self, close=None, wide=None, inset_scale=0.4):
        self.close, self.wide, self.inset_scale = close, wide, inset_scale

    def grab(self, env):
        c = self.close.grab(env) if self.close else None
        w = self.wide.grab(env) if self.wide else None
        if self.wide is None:
            return c
        if self.close is None or c is None or w is None:
            return w
        from PIL import Image

        h, wd = w.shape[:2]
        iw, ih = int(wd * self.inset_scale), int(h * self.inset_scale)
        small = np.asarray(Image.fromarray(c).resize((iw, ih), Image.LANCZOS))
        # top left, under the title bar
        out = w.copy()
        x0, y0, pad = 10, 68, 3
        out[y0:y0 + ih + 2 * pad, x0:x0 + iw + 2 * pad] = 235
        out[y0 + pad:y0 + pad + ih, x0 + pad:x0 + pad + iw] = small
        return out


def make_cameras(envs, u, k, a):
    origin = u.scene.env_origins[k].cpu().numpy()
    tip = (u.fixed_pos[k] + u.scene.env_origins[k]).cpu().numpy()
    close = wide = None
    if a.view in ("close", "both"):
        target = tip + np.array([0.0, 0.0, 0.02])
        w, h = (a.width, a.height) if a.view == "close" else (2 * a.width // 3, 2 * a.height // 3)
        close = envs.FieldCamera(target + np.array([0.16, -0.16, 0.09]), target, w, h)
    if a.view in ("wide", "both"):
        target = origin + np.array([0.36, 0.0, 0.32])
        wide = envs.FieldCamera(target + np.array([1.25, -1.55, 0.6]), target, a.width, a.height)
    return ViewCameras(close, wide)


def pull_status(pull, k):
    from study.cell.pull import PASSED, PULLING

    m, n = int(pull.mode[k]), int(pull.pulls[k])
    if m == PULLING:
        return f"pull test {n}: pulling"
    if m == PASSED:
        return "pull test: held"
    return f"pull test {n}: came out" if n else ""


def connector_caption(u, k, pred, t):
    dz, xy, _ = u.plug_offset()
    latched = bool(u.latched[k])
    if latched:
        state = "latched"
    elif float(dz[k]) > 0.016:   # the cavity is 16 mm deep
        state = "NOT latched, not in the header"
    elif float(xy[k]) > 0.004:
        state = "NOT latched, missed the header"
    else:
        state = f"NOT latched, {1000 * max(float(dz[k]), 0):.0f} mm from home"
    if u.release is not None and u.release.active[k]:
        doing = "accepted, arm lets go"
    elif u.pull is not None and pull_status(u.pull, k):
        doing = pull_status(u.pull, k)
    else:
        doing = f"says done: {pred:.2f}"
    return f"{state}    {doing}    {t / 15:.1f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--label", nargs="+")
    ap.add_argument("--fault")
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--env", type=int, nargs="+", default=[0], help="which layouts to film")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--search", help="spiral search config (configs/cell/search.yaml)")
    ap.add_argument("--search-clips", type=int, nargs="+", default=[],
                    help="which of the --ckpt clips run with the search (0-based); the same ckpt can appear twice")
    ap.add_argument("--home", action="store_true", help="home the arm before the reset, as in evaluate.py --home")
    ap.add_argument("--show-estimate", action="store_true",
                    help="draw a marker where the cell thinks the socket is")
    ap.add_argument("--view", choices=["close", "wide", "both"], default="close")
    ap.add_argument("--pull", help="connector pull test config (configs/cell/pull.yaml)")
    ap.add_argument("--pull-clips", type=int, nargs="+",
                    help="which of the --ckpt clips run the pull test (0-based; default all). The others trust the policy")
    ap.add_argument("--release", action="store_true",
                    help="open the gripper and back off once the cell accepts the part (use with --episode-s 14)")
    ap.add_argument("--probe", action="store_true",
                    help="no cameras: print how every layout ends, to pick which ones to film")
    ap.add_argument("--episode-s", type=float, help="episode length in seconds instead of the task's 10 s")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.probe:
        a.env = list(range(a.num_envs))
    labels = a.label or [Path(c).parent.name for c in a.ckpt]

    from study import envs

    envs.launch(headless=True, cameras=not a.probe, device=a.device)
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from study.cell.env import make
    from study.record import encode

    cfg0 = json.loads((Path(a.ckpt[0]).parent / "config.json").read_text())["config"]
    env = make(cfg0["task"], a.num_envs, a.seed, a.device, fault_seed=a.seed + 1, episode_s=a.episode_s)
    u = env.unwrapped
    u.home_on_reset = a.home
    venv = RslRlVecEnvWrapper(env, clip_actions=1.0)
    search = None
    if a.search:
        import yaml

        from study.cell.search import SearchCfg, SocketSearch

        search = SocketSearch(a.num_envs, SearchCfg(**yaml.safe_load(Path(a.search).read_text())), device=a.device)
    pull = None
    if a.pull:
        import yaml

        from study.cell.pull import PullCfg, PullTest

        pull = PullTest(a.num_envs, PullCfg(**yaml.safe_load(Path(a.pull).read_text())), device=a.device)
    connector = cfg0["task"] == "connector"
    marker = None
    if a.show_estimate:
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        marker = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/SocketEstimate",
            markers={"est": sim_utils.CylinderCfg(
                radius=0.0045, height=0.0006,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.2, 0.15), emissive_color=(0.5, 0.05, 0.0)))}))

    def show_estimate():
        if marker is not None:
            est = u.fixed_pos_obs_frame + u.init_fixed_pos_obs_noise + u.scene.env_origins
            marker.visualize(translations=est + torch.tensor([0.0, 0.0, 0.0004], device=est.device))

    cameras = {}
    clips = {k: [] for k in a.env}
    outcome = {k: [] for k in a.env}
    with torch.inference_mode():
        for clip, (ckpt, name) in enumerate(zip(a.ckpt, labels)):
            u.search = search if clip in a.search_clips else None
            u.pull = pull if a.pull_clips is None or clip in a.pull_clips else None
            if a.release:
                from study.cell.release import Release

                u.release = Release(a.num_envs, device=a.device)
            cfg = json.loads((Path(ckpt).parent / "config.json").read_text())["config"]
            runner = OnPolicyRunner(venv, copy.deepcopy(cfg["rsl_rl"]), log_dir=None, device=a.device)
            runner.load(ckpt, map_location=a.device)
            actor = runner.alg.actor
            actor.eval()
            u.faults.set_fixed(a.fault, a.level)
            u.faults.gen.manual_seed(a.seed + 1)
            torch.manual_seed(a.seed)
            obs, _ = venv.reset()
            actor.reset()
            show_estimate()
            if not cameras and not a.probe:
                for k in a.env:
                    cameras[k] = make_cameras(envs, u, k, a)
                for _ in range(3):
                    for cam in cameras.values():
                        cam.grab(env)
            frames = {k: [] for k in a.env}
            said = {k: None for k in a.env}
            ok = None
            # stop one step early: the last one resets the env
            for t in range(int(u.max_episode_length) - 2):
                act = actor(obs, stochastic_output=False)
                obs, _, _, _ = venv.step(act)
                show_estimate()
                ok = u._get_curr_successes(u.cfg_task.success_threshold, False)
                pred = (u.cmd[:, 6] + 1) / 2
                if connector:
                    ok = u.latched.clone()
                for k in a.env:
                    if said[k] is None and float(pred[k]) > 0.9:
                        said[k] = (t, bool(ok[k]))
                    f = cameras[k].grab(env) if k in cameras else None
                    if f is not None:
                        state = ("latched" if ok[k] else "not latched") if connector else ("seated" if ok[k] else "not seated")
                        sub = f"{state}    says done: {float(pred[k]):.2f}    t = {t / 15:.1f} s"
                        if connector:
                            sub = connector_caption(u, k, float(pred[k]), t)
                        frames[k].append(label(f, name, sub, bool(ok[k])))
            for k in a.env:
                clips[k].append(frames[k])
                outcome[k].append({"policy": name, "seated_at_end": bool(ok[k]), "said_done": said[k],
                                   **({"mm_from_home": round(1000 * float(u.plug_offset()[0][k]), 1),
                                       "mm_off_axis": round(1000 * float(u.plug_offset()[1][k]), 1)} if connector else {}),
                                   **({"let_go": bool(u.release.active[k])} if a.release else {}),
                                   **({"pulls": int(pull.pulls[k]), "pass_tick": int(pull.pass_tick[k])}
                                      if u.pull is not None else {})})
    from PIL import Image

    out = Path(a.out)
    for k in a.env:
        if a.probe:
            print(f"env {k}: {outcome[k]}", flush=True)
            continue
        n = min(len(c) for c in clips[k])
        joined = [np.concatenate([c[i] for c in clips[k]], axis=1) for i in range(n)]
        path = out if len(a.env) == 1 else out.with_name(f"{out.stem}_env{k}{out.suffix}")
        encode(joined, path, fps=max(1, round(15 * a.speed)))
        Image.fromarray(joined[-1]).save(path.with_suffix(".png"))
        print(f"env {k}: {outcome[k]} -> {path}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({str(k): v for k, v in outcome.items()}, indent=1))


if __name__ == "__main__":
    main()
