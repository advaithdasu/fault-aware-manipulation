import numpy as np
import pytest

pytest.importorskip("torch")

from study.envs import StateReader  # noqa: E402


def test_episodes_start_in_the_same_hemisphere():
    # two nearly identical gripper-down poses; w is about 0 and its sign is noise
    q = np.array([[0.003, 0.999, 0.04, 0.01], [-0.003, 0.999, 0.04, 0.01]])
    r = StateReader()
    out = r._continuous(q[:, None])[:, 0]
    assert np.abs(out[0] - out[1]).max() < 0.01


def test_no_flip_within_an_episode():
    r = StateReader()
    a = np.array([[[0.6, 0.8, 0.0, 0.0]]])
    b = np.array([[[-0.78, -0.62, 0.0, 0.0]]])   # same orientation family, other sign, largest comp now w
    r._continuous(a)
    assert r._continuous(b)[0, 0, 0] > 0
