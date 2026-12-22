import math

import pytest

torch = pytest.importorskip("torch")

from study.cell.search import FOUND, IDLE, PROBING, SearchCfg, SocketSearch


def run_toy(hole_xy, ticks=200, capture=0.0035, cfg=None):
    """The policy as the search sees it: the peg goes to the estimate, and in on the way down if the
    estimate is within `capture` of the hole; otherwise it rests on the socket face (31 mm)."""
    hole = torch.as_tensor(hole_xy, dtype=torch.float32)
    n = len(hole)
    s = SocketSearch(n, cfg)
    est = torch.zeros(n, 2)
    z = torch.full((n,), 0.045)
    for _ in range(ticks):
        est += s.step(z)[:, :2]
        up, height = s.lifting()
        near = (est - hole).norm(dim=1) < capture
        floor = torch.where(near, torch.full_like(z, 0.006), torch.full_like(z, 0.031))
        z = torch.where(up, height, torch.maximum(z - 0.004, floor))
    return s, est, z


def ring(r, k=12):
    a = torch.linspace(0, 2 * math.pi, k + 1)[:-1]
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], 1)


def test_finds_holes_off_centre():
    for r in (0.005, 0.0065):   # six points 5 mm out reach about 6.5 mm with this capture
        s, est, z = run_toy(ring(r))
        assert (s.mode == FOUND).all()
        assert (z < 0.01).all()


def test_leaves_the_policy_alone_when_it_gets_in_by_itself():
    s, est, z = run_toy(ring(0.002))
    assert (s.mode == IDLE).all() and (est == 0).all() and (z < 0.01).all()


def test_no_probe_while_the_peg_keeps_going_down():
    s = SocketSearch(4)
    z = torch.full((4,), 0.045)
    for _ in range(60):
        assert torch.equal(s.step(z), torch.zeros(4, 3))
        z = (z - 0.001).clamp_min(0.006)   # seated at the bottom: below min_height, never a stall
    assert (s.mode == IDLE).all()


def test_waits_for_the_policy_then_lifts_and_moves():
    cfg = SearchCfg()
    s = SocketSearch(1, cfg)
    z = torch.full((1,), 0.031)
    moves = []
    for _ in range(cfg.stall_ticks + 1):
        moves.append(s.step(z))
    assert all(m.abs().sum() == 0 for m in moves[:-1])
    assert torch.allclose(moves[-1][0, :2].norm(), torch.tensor(cfg.radius))
    assert moves[-1][0, 2] == 0
    up, height = s.lifting()
    assert up.all() and torch.allclose(height, torch.tensor(0.031 + cfg.lift))
    assert s.mode[0] == PROBING


def test_probes_cycle_through_the_ring():
    cfg = SearchCfg()
    s = SocketSearch(1, cfg)
    z = torch.full((1,), 0.031)
    seen = []
    for _ in range(400):
        d = s.step(z)
        if d.abs().sum() > 0:
            seen.append(s.offset[0].clone())
    pts = torch.stack(seen[: cfg.points])
    assert torch.allclose(pts.norm(dim=1), torch.full((cfg.points,), cfg.radius))
    assert len({tuple(p.round(decimals=5).tolist()) for p in pts}) == cfg.points
    assert torch.allclose(torch.stack(seen[cfg.points: 2 * cfg.points]), pts)


def test_reset_clears_one_env_only():
    s = SocketSearch(2)
    z = torch.full((2,), 0.031)
    for _ in range(s.cfg.stall_ticks + 5):
        s.step(z)
    assert (s.mode == PROBING).all()
    s.reset([0])
    assert s.mode[0] == IDLE and s.mode[1] == PROBING
    assert s.offset[0].abs().sum() == 0
