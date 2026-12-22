import pytest

torch = pytest.importorskip("torch")

from study.cell.env import CONNECTOR, latch_force


def push(dz_mm, xy_mm=0.0, latched=False):
    dz = torch.tensor([dz_mm * 1e-3])
    xy = torch.tensor([xy_mm * 1e-3])
    f, state = latch_force(dz, xy, torch.tensor([latched]))
    return float(f[0]), bool(state[0])


def test_no_push_above_the_ramp_or_off_axis():
    assert push(5.0) == (0.0, False)
    assert push(2.0, xy_mm=3.0) == (0.0, False)


def test_ramp_pushes_back_harder_as_the_plug_goes_in():
    f1, _ = push(2.8)
    f2, _ = push(1.5)
    assert 0 < f1 < f2 <= CONNECTOR["latch_peak"]


def test_click_then_hold():
    f, latched = push(0.8)
    assert latched and f == 0.0
    # pulled back past the hook: the latch pulls it in, up to the hold limit
    f, latched = push(3.0, latched=True)
    assert latched and f < 0 and -f <= CONNECTOR["latch_hold"]
