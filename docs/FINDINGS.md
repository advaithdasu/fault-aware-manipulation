# Bad training data

This is the cube-stacking study. The insertion experiments are in [CELL.md](CELL.md).

Robot demonstration logs often have timing problems: actions logged late, dropped ticks, joints that read frozen, observations sampled at the wrong time. I wanted to know which of these hurt a policy trained on the data, how much it takes, and whether a check on the data catches them first.

## Setup

A Franka stacks three cubes in Isaac Lab with relative end-effector control at 20 Hz. A scripted expert that sees the true cube poses recorded 500 demonstrations. It succeeds on 98% of new layouts.

I put each defect into a copy of the dataset at several levels and trained an MLP on each copy (two frames of state in, 8-step action chunks out, three seeds). Every policy ran 100 rollouts in the clean simulator on the same layouts. The control, trained on clean data, gets 88%. As in CELL.md, a defect is harmful if success drops at least 10 points and the 95% CI excludes zero. I set that before seeing results.

| ID | defect | levels |
|---|---|---|
| D1 | actions logged late | 1, 2, 3, 4 ticks |
| D2 | dropped ticks | 0.25, 0.5, 1, 2, 5% |
| D3 | joints frozen at their last value | 5, 10, 20, 40% of ticks |
| D4 | jitter in observation times | 0.5, 1, 1.5, 2 ticks std |
| D5-D7 | camera lag, stale frames, clock drift | only scanned, no policy trained |

A few points in the figures (D1 at 8 ticks, D2 at 20%, D3 at 1%, D4 at 0.25) are from the pilot and have one seed.

## What breaks the policy

![Success vs. defect level](figures/dose_response_t1.png)

Numbers are from [summary_t1.md](../results/summary_t1.md). Red circles are harmful.

- Late actions: one tick (50 ms) costs 19 points, and two or more give 0%. If only 30% of episodes are affected, one tick does nothing measurable and two cost 42 points.
- Dropped ticks: nothing measurable up to 0.5%, then 70% success at 1%, 16% at 2% and 0% at 5%. With 30% of episodes affected, no level hurts.
- Frozen joints: never harmful, even at 40% of ticks (-6, CI -14 to +2). The end-effector pose stays correct, which probably covers for the joints.
- Jitter: gradual. Nothing measurable at 0.5 ticks, then -21 at 1, -25 at 1.5 and -39 at 2.

A small constant shift between what the policy sees and what was done hurts far more than a lot of noise in what it sees.

## What epcheck catches

![Episodes flagged by epcheck](figures/recall_t1.png)

With default thresholds epcheck flags 0.9% of clean episodes. It misses the one-tick lag (1% flagged), since a uniform shift just looks like a faster controller. It also flags every level of dropped ticks and most frozen joints, including levels that do no harm.

`epcheck calibrate` sets thresholds from the results above ([thresholds.sim_derived.yaml](../configs/thresholds.sim_derived.yaml)). With those, every lag level is caught and clean episodes stay at 0.9%. Dropped ticks are all caught from 1% and mostly pass below that. Jitter is caught from 1 tick. Frozen joints are still flagged in 82-100% of episodes, because there was no harmful level to calibrate on ([summary_t1_tuned.md](../results/summary_t1_tuned.md)).

For the cameras, stale frames and clock drift are always caught. Camera lag is caught from 2 ticks, but not at 1 ([summary_cam.md](../results/summary_cam.md)).

## Without real sample times

The simulator logs when each sample was really taken. None of the six public datasets I scanned do. So I scanned everything again with those columns ignored:

| defect | flagged with sample times | without |
|---|---|---|
| late actions, all levels | 100% | 100% |
| dropped ticks, 1-5% | 100% | 7-16% |
| frozen joints | 82-100% | 82-100% |
| jitter, 1-2 ticks | 100% | 0-4% |
| camera lag, 2-8 ticks | 100% | missed |
| stale camera | 100% | 100% |
| camera clock drift | 100% | 2% |

Lag and frozen readings show up in the signals themselves. The rest mostly can't be seen, including dropped ticks, which are harmful from 1%. I count camera lag as missed: it gets flagged at 4 and 8 ticks, but only because my injection repeats the first frame at the start.

If you record robot data, log when each sample was actually taken.

## Can RL repair the damage?

I trained a small PPO policy on top of each frozen one, adding a correction to its actions, in the clean simulator for 14.7M steps ([summary_rl.md](../results/summary_rl.md), two seeds):

| policy trained on | before | after | change (95% CI) |
|---|---|---|---|
| actions 1 tick late | 69% | 75% | +6 (-5 to +16) |
| 1% dropped ticks | 61% | 65% | +4 (-8 to +15) |
| 1 tick jitter | 65% | 62% | -3 (-12 to +5) |
| actions 4 ticks late, or 5% dropped | 0% | 0% | 0 |
| clean data | 84% | 60% | -24 (-33 to -15) |

![Success during RL](figures/recovery_rl.png)

It didn't repair anything measurably, and it made the clean policy worse in both seeds. The two policies at 0% never succeed, so a success-only reward gives them nothing to learn from. My earlier tries with a shaped reward and bigger corrections did worse, and I kept going after my own go/no-go check had failed. A better RL setup might do it.

## Limitations

- One task, one robot, one kind of policy and scripted demonstrations, which are smoother than human ones.
- The calibrated thresholds were set and scored on the same scans, and they only fit this controller. Lag here is about 1.2 ticks on clean data, against 3.3-3.8 in the real datasets.
- The camera defects have no damage measurement.

## Rerun

`scripts/reproduce_small.sh` does one defect at three levels on one GPU. `scripts/reproduce_full.sh` does everything. In the code and the result files, tier 1 is the grid of imitation policies, `cam` is the camera scans and `rl` is the RL part. The main grid took about 4 hours on two RTX A5000s.
