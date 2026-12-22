import numpy as np

from study.cell.retry import DONE, HZ, stop


def traces():
    T = 300
    seated = np.zeros((3, T), bool)
    pred = np.zeros((3, T), np.uint8)
    seated[0, 30:] = True          # seats at 2 s, policy says done at 2.4 s
    pred[0, 36:] = DONE
    pred[1, 60:] = DONE            # says done at 4 s, never seats
    seated[2, 200:] = True         # seats at 13.3 s, never says done
    return seated, pred


def test_policy_signal():
    seated, pred = traces()
    ok, fd, cyc = stop(seated, pred, "pred", 10)
    assert ok.tolist() == [True, False, False]
    assert fd.tolist() == [False, True, False]
    assert np.allclose(cyc, [37 / HZ, 61 / HZ, 10])


def test_seat_signal_and_timeout():
    seated, pred = traces()
    ok, fd, cyc = stop(seated, pred, "seat", 10)
    assert ok.tolist() == [True, False, False] and not fd.any()
    ok, _, cyc = stop(seated, pred, "seat", 20)
    assert ok.tolist() == [True, False, True]
    assert np.allclose(cyc, [31 / HZ, 20, 201 / HZ])


def test_timeout_past_trace_end():
    seated, pred = traces()
    ok, _, cyc = stop(seated[:, :299], pred[:, :299], "pred", 20)
    assert ok[2] and cyc[2] == 299 / HZ
