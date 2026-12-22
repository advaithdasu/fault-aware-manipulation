import numpy as np

from study.cell.longer import ratio_gain, score


def pull(mode, env, start, held):
    mode[env, start:start + 15] = 1
    if held:
        mode[env, start + 15:] = 2


def traces():
    mode, latched = np.zeros((5, 317), np.uint8), np.zeros((5, 317), bool)
    pull(mode, 0, 60, True)            # passes at 5 s
    latched[0, 50:] = True
    pull(mode, 1, 90, False)           # comes out, then holds at 13.3 s
    pull(mode, 1, 185, True)
    latched[1, 180:] = True
    pull(mode, 2, 200, True)           # first pull only after 10 s
    latched[2, 190:] = True
    pull(mode, 3, 149, False)          # comes out at 10.9 s, then passes a jammed plug
    pull(mode, 3, 220, True)
    return mode, latched               # env 4 never pulls


def test_only_cycles_with_a_failed_pull_get_more_time():
    mode, latched = traces()
    good, bad, failed, sec = score(mode, latched, 0, False)
    assert good.tolist() == [True, False, False, False, False] and not bad.any()
    assert failed.tolist() == [False, True, False, True, False]
    assert np.allclose(sec, [5, 10, 10, 164 / 15, 10])

    good, bad, _, sec = score(mode, latched, 5, False)
    assert good.tolist() == [True, True, False, False, False]
    assert bad.tolist() == [False, False, False, True, False]
    assert np.allclose(sec, [5, 200 / 15, 10, 235 / 15, 10])

    good, _, failed, _ = score(mode, latched, 10, True)
    assert good.tolist() == [True, True, True, False, False] and failed.sum() == 2


def test_ratio_gain_counts_only_the_chosen_cycles():
    old = np.zeros((2, 1, 8), bool)
    new, among = old.copy(), old.copy()
    among[:, :, :4] = True
    new[:, :, :2] = True
    new[:, :, 6] = True   # outside
    assert abs(ratio_gain(new, old, among, reps=50)[0] - 50) < 1e-9
