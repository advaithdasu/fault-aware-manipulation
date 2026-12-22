import torch

from study.cell.pull import (
    PASSED,
    PULL_OBS,
    PULLING,
    WAIT,
    PullCfg,
    PullReward,
    PullTest,
    pull_stats,
)


def run(rise_per_tick, latched, ticks=40, pred=1.0, cfg=None):
    p = PullTest(1, cfg or PullCfg(ticks=5, cooldown=3, tries=2))
    z = torch.tensor([0.05])
    pulling_ticks = 0
    for _ in range(ticks):
        pulling, target = p.step(torch.tensor([pred]), z, torch.tensor([latched]))
        if pulling.item():
            pulling_ticks += 1
            z = z + rise_per_tick
            assert abs(target.item() - (p.z0.item() + p.cfg.lift)) < 1e-6
    return p, pulling_ticks


def test_latched_plug_passes_first_pull():
    p, n = run(0.0001, True)
    assert p.mode.item() == PASSED and p.pulls.item() == 1 and n == 5
    assert p.pass_tick.item() == 5 and p.passed_latched.item()


def test_loose_plug_fails_every_pull_then_gives_up():
    p, n = run(0.002, False)
    assert p.mode.item() == WAIT and p.pulls.item() == 2 and n == 10
    assert p.pass_tick.item() == -1


def test_no_pull_until_the_policy_says_done():
    p, n = run(0.002, False, pred=0.5)
    assert p.pulls.item() == 0 and n == 0


def test_escape_is_recorded_when_a_loose_plug_sticks():
    p, _ = run(0.0, False)
    assert p.mode.item() == PASSED and not p.passed_latched.item()


def test_no_new_pull_after_the_cycle_ends():
    p, n = run(0.0, True, ticks=30, cfg=PullCfg(ticks=5, last_start=-1))
    assert p.pulls.item() == 0 and n == 0


class FakePull:
    def __init__(self, mode, latched):
        self.mode = torch.tensor([mode])
        self.passed_latched = torch.tensor([latched])


def rewards(modes, latched, raw):
    r = PullReward(1, bonus=20.0, fail_cost=5.0)
    return [r.step(torch.tensor([x]), FakePull(m, latched and m == PASSED)).item() for m, x in zip(modes, raw)]


def test_reward_stands_still_while_pulling_and_pays_for_a_latched_pass():
    out = rewards([WAIT, PULLING, PULLING, PASSED, PASSED], True, [3.0, -1.0, -1.0, 0.5, 0.5])
    assert out == [3.0, 3.0, 3.0, 23.0, 3.0]


def test_a_failed_pull_costs_once_and_an_escape_pays_nothing():
    assert rewards([WAIT, PULLING, WAIT, WAIT], False, [3.0, 0.0, 1.0, 1.5]) == [3.0, 3.0, -4.0, 1.5]
    assert rewards([WAIT, PULLING, PASSED], False, [2.0, 0.0, 0.0]) == [2.0, 2.0, 2.0]


def test_pull_state_seen_by_the_policy():
    p, _ = run(0.002, False)
    assert p.observe().shape == (1, PULL_OBS)
    assert p.observe().tolist() == [[0.0, 1.0, 0.0, 1.0]]   # last pull came out, all tries used
    p, _ = run(0.0001, True)
    assert p.observe().tolist() == [[0.0, 0.0, 1.0, 0.5]]


def test_recovery_counts_only_episodes_with_a_failed_pull():
    # passed first time; failed then passed; failed and never passed; failed then escaped
    s = pull_stats(torch.tensor([1, 2, 3, 2]), torch.tensor([40, 90, -1, 90]),
                   torch.tensor([True, True, False, False]))
    assert s["n_failed"] == 3 and abs(s["recovery"] - 1 / 3) < 1e-6
    assert s["good"] == 0.5 and s["escape"] == 0.25
