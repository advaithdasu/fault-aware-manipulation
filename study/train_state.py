"""Train the Tier 1 state policy on one dataset. Same hyperparameters for every grid cell.

    python -m study.train_state --data data/injected/D1_k2 --val data/clean_state --split configs/split.json \
        --config configs/train_state.yaml --seed 0 --out runs/D1_k2_s0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from study.lerobot_io import read_dataset
from study.policy import ChunkMLP, Normalizer, windows
from study.provenance import provenance


def policy_input(ep) -> np.ndarray:
    """Robot state, plus object poses when the dataset has them."""
    parts = [ep["state"]]
    if ep.get("env_state") is not None:
        parts.append(ep["env_state"])
    return np.concatenate(parts, axis=1).astype(np.float32)


def load_pairs(root, history, horizon, episodes=None):
    obs, act, n = [], [], 0
    names = None
    for ep in read_dataset(root, episodes=episodes):
        o, a = windows(policy_input(ep), ep["action"].astype(np.float32), history, horizon)
        obs.append(o)
        act.append(a)
        n += 1
        names = (list(ep["state_names"]) + list(ep.get("env_state_names") or []), ep["action_names"])
    if not obs:
        raise ValueError(f"no episodes read from {root}")
    return np.concatenate(obs), np.concatenate(act), n, names


def pick_device(requested=None):
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def train(data, val, split, cfg, seed, out, device=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = pick_device(device)
    h, H = cfg["history"], cfg["horizon"]

    # `data` only holds training episodes; validation uses the clean val split
    split = json.loads(Path(split).read_text()) if split else {}
    obs, act, n_train, (s_names, a_names) = load_pairs(data, h, H)
    v_obs = v_act = None
    if val and split.get("val"):
        v_obs, v_act, _, _ = load_pairs(val, h, H, split["val"])

    flat_s, flat_a = obs[:, -1], act[:, 0]
    sn = Normalizer(flat_s.mean(0), flat_s.std(0))
    an = Normalizer(flat_a.mean(0), flat_a.std(0))
    gi = a_names.index("gripper") if "gripper" in a_names else None
    if gi is not None:
        an.mean[gi], an.std[gi] = 0.0, 1.0

    model = ChunkMLP(obs.shape[2], act.shape[2], h, H, cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
    X = torch.from_numpy(sn(obs)).to(device)
    Y = torch.from_numpy(an(act)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = int(np.ceil(len(X) / cfg["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * steps_per_epoch, pct_start=0.05)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    log, t0 = [], time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(X), generator=gen).to(device)
        total = 0.0
        for i in range(steps_per_epoch):
            b = perm[i * cfg["batch_size"]:(i + 1) * cfg["batch_size"]]
            loss = torch.nn.functional.l1_loss(model(X[b]), Y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        row = {"epoch": epoch, "train_l1": total / len(X)}
        if v_obs is not None and (epoch % 10 == 9 or epoch == cfg["epochs"] - 1):
            model.eval()
            with torch.no_grad():
                vx = torch.from_numpy(sn(v_obs)).to(device)
                vy = torch.from_numpy(an(v_act)).to(device)
                row["val_l1"] = torch.nn.functional.l1_loss(model(vx), vy).item()
        log.append(row)

    ckpt = {
        "model": model.state_dict(),
        "arch": {"state_dim": obs.shape[2], "action_dim": act.shape[2], "history": h, "horizon": H,
                 "hidden": cfg["hidden"], "layers": cfg["layers"], "dropout": cfg["dropout"]},
        "state_norm": sn.to_dict(),
        "action_norm": an.to_dict(),
        "state_names": s_names,
        "action_names": a_names,
        "gripper_index": gi,
        "config": cfg,
        "seed": seed,
        "data": str(data),
    }
    torch.save(ckpt, out / "policy.pt")
    summary = {
        "data": str(data),
        "seed": seed,
        "episodes": n_train,
        "samples": int(len(X)),
        "train_seconds": round(time.time() - t0, 1),
        "final_train_l1": log[-1]["train_l1"],
        "final_val_l1": log[-1].get("val_l1"),
        "device": device,
        "log": log,
        "provenance": provenance(),
    }
    (out / "train.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ChunkMLP(**ck["arch"])
    model.load_state_dict(ck["model"])
    return model, Normalizer.from_dict(ck["state_norm"]), Normalizer.from_dict(ck["action_norm"]), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val")
    ap.add_argument("--split")
    ap.add_argument("--config", default="configs/train_state.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    s = train(a.data, a.val, a.split, cfg, a.seed, a.out, a.device)
    print(f"trained on {s['episodes']} episodes in {s['train_seconds']} s, train L1 {s['final_train_l1']:.4f}, val L1 {s['final_val_l1']}")


if __name__ == "__main__":
    main()
