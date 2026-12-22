import torch

from study.cell.release import LIFT, OPEN, OPEN_TICKS, STEP, Release


def test_opens_first_then_lifts_and_leaves_other_envs_alone():
    r = Release(2)
    pos, quat = torch.zeros(2, 3), torch.tensor([[1.0, 0, 0, 0]] * 2)
    want = torch.full((2, 3), 0.5)
    accept = torch.tensor([True, False])
    for _ in range(OPEN_TICKS):
        r.step(accept, pos, quat)
        p, _, grip = r.targets(pos, want, quat)
        assert p[0].tolist() == [0, 0, 0] and p[1].tolist() == [0.5] * 3
        assert abs(grip[0].item() - OPEN) < 1e-6 and grip[1].item() == 0
    for _ in range(60):   # an arm that follows its target exactly
        r.step(accept, pos, quat)
        p, _, _ = r.targets(pos, want, quat)
        assert p[0, 2] - pos[0, 2] <= STEP + 1e-6
        pos = torch.where(r.active[:, None], p, pos)
    assert abs(pos[0, 2].item() - LIFT) < 1e-6
    r.reset(torch.tensor([0]))
    assert not r.active.any()
