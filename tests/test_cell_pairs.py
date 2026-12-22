import numpy as np

from study.cell.pairs import interaction


def test_additive_drops_give_zero_extra():
    clean = np.ones((2, 1000))
    a, b, ab = clean.copy(), clean.copy(), clean.copy()
    a[:, :100] = 0            # each fault fails a different 10%
    b[:, 100:200] = 0
    ab[:, :200] = 0           # together they fail both sets
    p, lo, hi = interaction(ab, a, b, clean, reps=200)
    assert p == 0 and lo <= 0 <= hi


def test_compounding_shows_up_as_positive_extra():
    clean = np.ones((2, 1000))
    a, b, ab = clean.copy(), clean.copy(), clean.copy()
    a[:, :50] = 0
    b[:, 50:100] = 0
    ab[:, :400] = 0           # 40 points lost against 5 + 5
    p, lo, hi = interaction(ab, a, b, clean, reps=200)
    assert abs(p - 30) < 1e-9 and lo > 20
