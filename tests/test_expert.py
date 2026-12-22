
import pytest
import yaml

torch = pytest.importorskip("torch")

from study.expert import StackExpert, quat_mul, quat_to_axis_angle, yaw_of, yaw_quat  # noqa: E402


class ToyStack:
    """Kinematic stand-in: the hand moves where it is told, cubes stick to a closed hand."""

    def __init__(self, n, size, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.n, self.size = n, size
        xy = torch.stack([0.45 + 0.12 * torch.rand(n, 3, generator=g), -0.2 + 0.4 * torch.rand(n, 3, generator=g)], -1)
        for i in range(n):  # spread cubes so they don't overlap
            xy[i, 1] = xy[i, 0] + torch.tensor([0.0, 0.1])
            xy[i, 2] = xy[i, 0] + torch.tensor([0.0, -0.1])
        self.cube_pos = torch.cat([xy, torch.full((n, 3, 1), size / 2)], -1)
        self.cube_quat = yaw_quat(0.6 * (torch.rand(n, 3, generator=g) - 0.5))
        self.ee_pos = torch.tensor([0.4, 0.0, 0.4]).repeat(n, 1)
        self.ee_quat = torch.tensor([0.0, 1.0, 0.0, 0.0]).repeat(n, 1)
        self.held = torch.full((n,), -1, dtype=torch.long)
        self.width = torch.full((n,), 0.08)

    def obs(self):
        return {"ee_pos": self.ee_pos.clone(), "ee_quat": self.ee_quat.clone(), "cube_pos": self.cube_pos.clone(),
                "cube_quat": self.cube_quat.clone(), "gripper_width": self.width.clone()}

    def step(self, a, cfg):
        self.ee_pos = self.ee_pos + a[:, :3] * cfg["pos_scale"]
        aa = a[:, 3:6] * cfg["rot_scale"]
        ang = aa.norm(dim=-1, keepdim=True)
        axis = aa / ang.clamp_min(1e-9)
        dq = torch.cat([torch.cos(ang / 2), axis * torch.sin(ang / 2)], -1)
        self.ee_quat = quat_mul(dq, self.ee_quat)
        for i in range(self.n):
            if a[i, 6] < 0 and self.held[i] < 0:
                d = (self.cube_pos[i] - self.ee_pos[i]).norm(dim=-1)
                k = int(d.argmin())
                if d[k] < 0.015:
                    self.held[i] = k
            elif a[i, 6] > 0 and self.held[i] >= 0:
                k = int(self.held[i])
                self.held[i] = -1
                below = [j for j in range(3) if j != k and (self.cube_pos[i, j, :2] - self.cube_pos[i, k, :2]).norm() < self.size * 0.7]
                top = max([float(self.cube_pos[i, j, 2]) + self.size / 2 for j in below], default=0.0)
                self.cube_pos[i, k, 2] = top + self.size / 2
            if self.held[i] >= 0:
                self.cube_pos[i, self.held[i]] = self.ee_pos[i]
                self.cube_quat[i, self.held[i]] = yaw_quat(yaw_of(self.ee_quat[i]) - yaw_of(torch.tensor([0.0, 1.0, 0.0, 0.0])))

    def stacked(self):
        p = self.cube_pos
        ok1 = ((p[:, 1, :2] - p[:, 0, :2]).norm(dim=-1) < 0.02) & ((p[:, 1, 2] - p[:, 0, 2] - self.size).abs() < 0.005)
        ok2 = ((p[:, 2, :2] - p[:, 1, :2]).norm(dim=-1) < 0.02) & ((p[:, 2, 2] - p[:, 1, 2] - self.size).abs() < 0.005)
        return ok1 & ok2


@pytest.fixture
def cfg():
    return yaml.safe_load(open("configs/expert.yaml"))


def test_axis_angle_roundtrip():
    q = yaw_quat(torch.tensor([0.3]))
    aa = quat_to_axis_angle(q)
    assert aa[0, 2].item() == pytest.approx(0.3, abs=1e-6)


def test_expert_stacks_in_toy_env(cfg):
    env = ToyStack(16, cfg["cube_size"])
    ex = StackExpert(cfg, 16)
    for _ in range(600):
        a = ex.act(env.obs())
        assert a.abs().max() <= cfg["action_clip"] + 1e-6
        env.step(a, cfg)
        if ex.done.all():
            break
    assert ex.done.all()
    assert env.stacked().float().mean() == 1.0


def test_reset_restarts_one_env(cfg):
    env = ToyStack(2, cfg["cube_size"])
    ex = StackExpert(cfg, 2)
    for _ in range(30):
        env.step(ex.act(env.obs()), cfg)
    ex.reset([1])
    assert ex.phase[1] == 0 and ex.pair[1] == 0
    assert ex.phase[0] != 0 or ex.pair[0] != 0
