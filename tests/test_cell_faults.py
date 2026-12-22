import pytest

torch = pytest.importorskip("torch")

from study.cell.faults import CellFaults

N, A, OBS = 64, 7, 24
POSE, FORCE = slice(0, 13), slice(13, 16)


def make(kind=None, level=0.0, n=N):
    f = CellFaults(n, POSE, FORCE, seed=0)
    f.set_fixed(kind, level)
    ids = torch.arange(n)
    f.reset(ids)
    f.prime(ids, torch.zeros(n, A))
    return f


def test_clean_is_identity():
    f = make()
    for t in range(20):
        act = torch.randn(N, A)
        assert torch.equal(f.command(act), act)
        obs = torch.randn(N, OBS)
        assert torch.equal(f.observe(obs), obs)
    assert torch.equal(f.fixture(torch.arange(N)), torch.zeros(N, 3))


def test_action_lag_delays_by_k():
    f = make("act_lag", 3)
    sent = [torch.full((N, A), float(t + 1)) for t in range(10)]
    got = [f.command(s) for s in sent]
    assert torch.all(got[0] == 0) and torch.all(got[2] == 0)   # still the primed first command
    for t in range(3, 10):
        assert torch.all(got[t] == t - 2)


def test_action_drop_holds_last_command():
    f = make("act_drop", 0.5, n=4096)
    f.command(torch.zeros(4096, A))
    out = f.command(torch.ones(4096, A))
    held = (out == 0).all(1)
    assert 0.45 < held.float().mean() < 0.55
    assert torch.all(out[~held] == 1)


def test_ft_offset_magnitude_and_only_force():
    f = make("ft_offset", 5.0)
    obs = torch.zeros(N, OBS)
    out = f.observe(obs)
    assert torch.allclose(out[:, FORCE].norm(dim=1), torch.full((N,), 5.0), atol=1e-5)
    assert torch.all(out[:, :13] == 0) and torch.all(out[:, 16:] == 0)


@pytest.mark.parametrize("p", [0.25, 0.5, 0.75])
def test_ft_stale_long_run_fraction(p):
    f = make("ft_stale", p, n=2048)
    repeats = []
    for t in range(200):
        obs = torch.zeros(2048, OBS)
        obs[:, FORCE] = t + 1.0                  # a reading that changes every tick
        out = f.observe(obs)
        if t > 20:
            repeats.append((out[:, 13] != t + 1.0).float().mean())
    assert abs(float(torch.stack(repeats).mean()) - p) < 0.04


def test_pose_lag_only_pose():
    f = make("pose_lag", 2)
    for t in range(6):
        obs = torch.full((N, OBS), float(t))
        out = f.observe(obs)
        assert torch.all(out[:, POSE] == max(t - 2, 0))
        assert torch.all(out[:, 13:] == t)


def test_fixture_offset_is_horizontal_mm():
    f = make("fixture_offset", 4.0)
    off = f.fixture(torch.arange(N))
    assert torch.allclose(off.norm(dim=1), torch.full((N,), 0.004))
    assert torch.all(off[:, 2] == 0)


def test_random_mix_respects_ranges():
    f = CellFaults(5000, POSE, FORCE, seed=1)
    f.set_random(0.3, {"act_lag": (1, 4), "ft_offset": (0.5, 10.0)})
    f.reset(torch.arange(5000))
    active = (f.levels > 0).sum(1)
    assert active.max() == 1                       # training draws one fault at a time
    assert 0.27 < (active == 0).float().mean() < 0.33
    lag = f.level("act_lag")[f.level("act_lag") > 0]
    assert torch.all(lag == lag.round()) and lag.min() >= 1 and lag.max() <= 4
    off = f.level("ft_offset")[f.level("ft_offset") > 0]
    assert off.min() >= 0.5 and off.max() <= 10


def test_fault_rng_is_separate_from_torch_global():
    torch.manual_seed(0)
    a = torch.rand(3)
    torch.manual_seed(0)
    make("act_drop", 0.5).command(torch.ones(N, A))
    assert torch.equal(torch.rand(3), a)


def test_two_faults_at_once():
    f = make({"act_lag": 2, "ft_offset": 3.0})
    assert torch.all(f.level("act_lag") == 2) and torch.all(f.level("ft_offset") == 3)
    assert torch.all(f.level("pose_lag") == 0)
    got = [f.command(torch.full((N, A), float(t + 1))) for t in range(5)]
    assert torch.all(got[4] == 3)
    out = f.observe(torch.zeros(N, OBS))
    assert torch.allclose(out[:, FORCE].norm(dim=1), torch.full((N,), 3.0), atol=1e-5)
    assert torch.all(out[:, :13] == 0)


def test_new_spec_replaces_old():
    f = make({"act_lag": 2, "ft_offset": 3.0})
    f.set_fixed("pose_lag", 1)
    f.reset(torch.arange(N))
    assert torch.all(f.level("pose_lag") == 1) and torch.all(f.levels.sum(1) == 1)
    f.set_fixed(None)
    f.reset(torch.arange(N))
    assert torch.all(f.levels == 0)
