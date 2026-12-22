import numpy as np

from study.cell.retry import DONE, HZ
from study.cell.seat import held, score, signals, stop_at, threshold


def test_held_needs_consecutive_ticks():
    ok = np.array([[1, 1, 0, 1, 1, 1, 1]], bool)
    assert held(ok, 3).tolist() == [[False, False, False, False, False, True, True]]
    assert held(ok, 1).tolist() == ok.tolist()


def test_stop_at_timeout():
    fire = np.zeros((2, 300), bool)
    fire[0, 40] = True
    seated = np.zeros((2, 300), bool)
    seated[1, 100:] = True
    t, hit, s = stop_at(fire, seated, 10)
    assert t.tolist() == [40, 149] and hit.tolist() == [True, False] and s.tolist() == [False, True]


def run(T=300):
    """Two episodes: 0 seats at tick 50; 1 jams 3 mm short but reads deep (grip offset)."""
    seated = np.zeros((2, T), bool)
    seated[0, 50:] = True
    cell_h = np.full((2, T), 4000, np.int16)            # 40 mm above the socket top
    cell_h[0, 50:] = -2200                              # in 0.01 mm
    cell_h[1, 80:] = -2150
    true_dz = np.full((2, T), 6000, np.int16)
    true_dz[0, 50:] = 50
    true_dz[1, 80:] = 300
    pred = np.zeros((2, T), np.uint8)
    pred[0, 70:] = DONE
    pred[1, 90:] = DONE
    return {"clean/seated": seated, "clean/cell_h": cell_h, "clean/true_dz": true_dz, "clean/pred": pred}


def test_threshold_from_seated_ticks():
    cal = {0: (None, run())}
    assert np.isclose(threshold(cal, 100), -0.022)


def test_depth_check_takes_a_jammed_peg():
    seeds = {0: (None, run())}
    ok, fs, cyc, dz, xy = score(seeds, "clean", "depth", 20, -0.021)
    assert ok.tolist() == [[True, False]] and fs.tolist() == [[False, True]]
    assert np.allclose(cyc, [[53 / HZ, 83 / HZ]]) and np.allclose(dz, [[0.5, 3.0]]) and np.isnan(xy).all()
    ok, fs, _, _, _ = score(seeds, "clean", "seat", 20, -0.021)
    assert ok.tolist() == [[True, False]] and not fs.any()
    _, sig = signals(run(), "clean", -0.0219)    # too strict for the jammed peg
    assert not sig["depth"][1].any() and sig["pred+depth"][0, 70] and not sig["pred+depth"][0, 69]


def test_settled_waits_for_the_peg_to_stop():
    arr = run()
    arr["clean/cell_h"][0, 50:60] = np.linspace(-1000, -2200, 10)   # still sliding down
    _, sig = signals(arr, "clean", -0.0095)
    assert sig["depth"][0].argmax() == 52 and sig["settled"][0].argmax() == 66
