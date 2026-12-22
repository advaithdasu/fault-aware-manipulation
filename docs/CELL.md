# Faults in an assembly cell

What happens to an RL insertion policy when the robot cell around it has problems: late or lost commands, a bad force sensor, a slow pose estimate, or a part in the wrong place? I tested which faults break it, whether it notices, whether training with them helps, and whether they show up in the logs.

## Setup

The task is FORGE peg insertion from Isaac Lab (Noseworthy et al., 2024). A Franka holds an 8 mm peg above a randomly placed socket and has 10 s at 15 Hz to seat it. The policy sees its fingertip pose relative to where it thinks the socket is, the wrist force and its last command. It outputs a pose target and a success prediction, which a cell would use to decide the part is in. FORGE also randomizes the controller gains and adds a force dead zone, so the policy has to use force to finish.

Policies are PPO (rsl_rl) with an LSTM, trained for 13.1M steps. FORGE needed two fixes to work on Isaac Lab 3. There are two versions with three seeds each:

- Stock: FORGE as published.
- Fault-aware: same recipe, but each episode gets one random fault (30% get none). The top level of each fault is never trained on.

Every policy runs each fault at four levels on the same 1,024 layouts:

| fault | what happens | levels |
|---|---|---|
| command latency | the controller gets the command from k ticks ago (1 tick = 67 ms) | 1, 2, 4, 8 ticks |
| lost commands | the new command doesn't arrive and the controller keeps the last one | 25-90% of ticks |
| force offset | constant offset in a random direction | 1, 2, 3, 5 N |
| force stalls | the reading repeats its last value | 25-90% of ticks |
| pose lag | pose and velocity are k ticks old | 1, 2, 4, 8 ticks |
| fixture offset | the socket isn't where the cell thinks it is | 2, 4, 6, 8 mm |

I call a fault level harmful if success drops by at least 10 points and the 95% CI excludes zero. "False done" means the success prediction passed 0.9 while the peg wasn't seated. The 10-point rule was set before any results. The 0.9 threshold was picked from clean pilot runs; I had first planned on 0.5, which is also in the tables. Full table: [results/cell/summary.md](../results/cell/summary.md).

## What breaks the policy

![Seated rate vs. fault level](figures/cell_dose_response.png)

The stock policy seats 98.2% of pegs with no fault. Every fault breaks it at some level:

- Two ticks of command latency cost 18 points, and four ticks cut success to about half.
- A force sensor 3 N off costs 25 points. At 5 N only 31% seat.
- A socket 4 mm off costs 28 points. At 8 mm only 11% seat.
- Losing 75% of commands costs 38 points, but losing 25% does nothing measurable.
- Stalled force readings matter least: even at 90% they cost 30 points.

The policy often doesn't notice. False done is 1.9% on clean runs and 47% with four ticks of latency. At the harmful levels of latency, lost commands, force stalls and pose lag, the policy said it was done in 74-90% of the failures. With a force offset or a misplaced fixture it's 29-40%.

![False done vs. fault level](figures/cell_false_done.png)

## Training with faults

| fault | stock | fault-aware | change (95% CI) |
|---|---|---|---|
| none | 98.2 | 96.9 | -1.3 (-2.3 to -0.4) |
| latency, 4 ticks | 51.5 | 76.4 | +25.0 (+19.3 to +30.8) |
| latency, 8 ticks* | 23.5 | 51.3 | +27.8 (+22.2 to +33.5) |
| force offset, 3 N | 73.7 | 88.6 | +14.9 (+3.4 to +23.7) |
| force offset, 5 N* | 30.8 | 60.5 | +29.7 (+14.1 to +42.5) |
| pose lag, 8 ticks* | 36.6 | 74.3 | +37.7 (+28.2 to +46.5) |
| lost commands, 90%* | 20.6 | 36.4 | +15.7 (+11.2 to +20.3) |
| force stalls, 90%* | 68.6 | 82.0 | +13.4 (+7.4 to +20.1) |
| fixture offset, 4 mm | 70.0 | 67.2 | -2.8 (-6.0 to +0.4) |
| fixture offset, 6 mm | 32.2 | 33.9 | +1.6 (-2.7 to +5.5) |

\* not trained on

It costs 1.3 points on clean runs and helps at the harmful levels of every timing and sensor fault, including levels it never saw. False done at four ticks of latency drops from 47% to 12%.

![Stock and fault-aware policies with a force sensor 5 N off zero](figures/cell_ft_offset.gif)

It doesn't help with a misplaced fixture. My guess is that with the other faults the information is still in the inputs, just late or shifted, and the LSTM can work around that. With a misplaced fixture the policy has to feel around for the hole.

## Two faults at once

I took each fault at the largest level that didn't hurt the stock policy and ran all 15 pairs ([results/cell/pairs.md](../results/cell/pairs.md)).

![Seated rate with one fault and two at once](figures/cell_pairs.png)

For the stock policy, each fault alone costs 2.6 to 9.2 points. Together, 14 of 15 pairs are harmful and cost 11 to 23 points. Most pairs cost about the sum of the two, but the timing faults are worse than that: latency plus pose lag costs 21.2 points against 8.3 for the two separately. None of the pairs is harmful for the fault-aware policy, even though it only trained on one fault at a time. Its worst pair costs 9.7 points.

So checking each tolerance separately isn't enough for the stock policy.

## A misplaced fixture

I tried a few ways to fix this one ([results/cell/fixture.md](../results/cell/fixture.md)).

A scripted search didn't work. Factories often slide the part in a spiral until it drops in, but FORGE's force dead zone makes small scripted moves stick and then jump. The best version I found lifts the peg when it stalls and lets the policy try again at points on a 5 mm ring. It gains 4.7 points at 8 mm and loses 4 to 7 on clean runs and small offsets.

Fine-tuning works better. I trained each stock policy for 100 more iterations on offsets of 0-6 mm:

| offset | stock | fine-tuned | change (95% CI) |
|---|---|---|---|
| none | 98.0 | 97.3 | -0.7 (-2.2 to +0.7) |
| 2 mm | 93.6 | 95.5 | +2.0 (+0.2 to +3.7) |
| 4 mm | 69.9 | 78.5 | +8.6 (+5.0 to +12.3) |
| 6 mm | 33.2 | 46.9 | +13.7 (+7.9 to +19.1) |
| 8 mm* | 12.1 | 20.8 | +8.7 (+5.2 to +11.9) |

\* not trained on. Stock numbers differ slightly from the main table because the arm is homed before each reset here.

It didn't make any other fault measurably worse. Training to 300 iterations added nothing measurable.

![Stock and fine-tuned policies with the socket 6 mm off](figures/cell_fixture.gif)

Part of the problem is time. With 20 s per episode instead of 10, the fine-tuned policy seats 59.0% at 6 mm instead of 46.9%. The other two policies gain about as much. Training on 20 s episodes was worse than training on 10 s ones and then giving more time.

## Knowing when it's done

A longer timeout barely slows down normal cycles (0.11 s on average), so what matters is when the cell decides to stop. I scored different stop rules on the same 20 s runs ([retry.md](../results/cell/retry.md), [seat.md](../results/cell/seat.md)). For the fine-tuned policy with a 20 s timeout:

| stop when | clean | 6 mm offset |
|---|---|---|
| policy says done | 96.2% in 4.8 s, 3.3% false | 53.7% in 10.8 s, 25.2% false |
| arm is deep enough and stopped | 95.9% in 3.2 s, 3.7% false | 52.8% in 9.5 s, 30.8% false |
| perfect check (simulator truth) | 98.3% in 2.9 s | 59.1% in 11.9 s |

The second rule is something a real cell could measure from the arm's position. It ends normal cycles sooner but gets about as many wrong. The peg can sit up to 3 mm higher or lower in the gripper, and a peg pushed down next to the socket looks just as deep as a seated one. I added the "stopped" condition after seeing the first run, because depth alone fired while the peg was still moving.

So the part itself has to be checked. I tried that on the connector below.

## Gear meshing

I ran the same recipe on FORGE's gear task to see if it only works on pegs ([results/cell/gear.md](../results/cell/gear.md)). All three seeds learned it and mesh 95.5-96.7% of gears on new layouts. False done is 6.3%, higher than the 1.9% for pegs. I didn't run the faults on gears.

![Stock policy meshing a gear](figures/cell_gear.gif)

## A connector that has to latch

Next I wanted a part a factory would actually use. I built a sealed 2-pin connector in code and put it into the peg task. It has 0.3 mm of clearance per side and clicks over the last 3 mm. A part is good if it's latched at the end.

![Latched rate vs. fault level on the connector](figures/cell_connector_dose_response.png)

| fault | stock | fault-aware | change (95% CI) |
|---|---|---|---|
| none | 95.1 | 94.8 | -0.3 (-2.1 to +1.5) |
| latency, 4 ticks | 32.5 | 60.5 | +28.1 (+23.1 to +33.6) |
| latency, 8 ticks* | 11.3 | 27.0 | +15.8 (+10.9 to +20.6) |
| pose lag, 8 ticks* | 26.6 | 61.4 | +34.8 (+24.7 to +44.9) |
| lost commands, 75% | 47.5 | 66.5 | +19.0 (+15.3 to +22.8) |
| force stalls, 90%* | 66.2 | 79.1 | +12.9 (+9.4 to +16.2) |
| force offset, 5 N* | 29.4 | 31.8 | +2.4 (-7.8 to +13.3) |
| fixture offset, 6 mm | 20.0 | 16.8 | -3.2 (-5.8 to -0.6) |

\* not trained on

The timing results carry over. The big gain with a force offset doesn't, and the fault-aware policy is slightly worse with a misplaced header. Full table: [connector/summary.md](../results/cell/connector/summary.md).

### Pull test

Factories check a connector by pulling on it. Here, when the policy says done, the cell pulls up for a second. If the plug rises less than 3 mm it passes. Otherwise the policy tries again, up to 3 pulls ([connector_pull.md](../results/cell/connector_pull.md)).

Unlatched plugs shipped, % of cycles:

| | trusting the policy | with the pull test |
|---|---|---|
| stock, no fault | 4.9 | 1.0 |
| stock, latency 4 ticks | 25.0 | 1.1 |
| stock, force offset 5 N | 15.1 | 3.0 |
| fault-aware, no fault | 4.8 | 1.8 |
| fault-aware, latency 4 ticks | 6.4 | 1.8 |

![Bad and good parts shipped vs. command latency](figures/cell_connector_pull.png)

With the 10 s limit, the pull test keeps bad parts at about 3.5% or below in every setting I ran. It adds 1-2 s per part. The 25% is an average over three seeds that differ a lot (8%, 19% and 48%). It catches bad parts but doesn't make more good ones: with four ticks of latency, only 1-2% of the cycles with a failed pull end in a latched part.

I tried fine-tuning with the pull test running so the policy would learn to recover. The first seed got worse at it, so I stopped. Time turned out to be the main limit again. Without any more training ([connector_pull_long.md](../results/cell/connector_pull_long.md)):

| time limit | recovered after a failed pull | good parts | bad parts | mean cycle |
|---|---|---|---|---|
| 10 s | 14% | 71.7% | 1.8% | 7.8 s |
| 10 s, plus 10 s after a failed pull | 51% | 73.5% | 2.1% | 8.1 s |
| 20 s | 51% | 86.8% | 3.1% | 9.5 s |

These are averages over five settings for the fault-aware policies.

## Do the logs show it?

I logged 64 episodes per setting (fingertip pose, force, commands) and ran epcheck on them ([detection.md](../results/cell/detection.md)).

- The default thresholds flag 73% of clean episodes, because this controller's lag varies a lot.
- Thresholds set from clean runs bring that down to 3%. They still catch force stalls every time and a 5 N offset in 98% of episodes, but mostly miss latency and lost commands.
- Comparing the whole log with known-good runs works better. It flags 90-100% of logs with latency from 2 ticks, lost commands from 75% or a force offset from 2 N, and none of the clean ones.

It detects the fault, though, whether or not parts are failing. The known-good runs also have to come from the same policy: with the stock policy's as reference, 25% of the fault-aware policy's clean logs get flagged. A misplaced fixture mostly doesn't show up, because everything in the log is measured from the wrong socket position.

## Limitations

- It's all simulation, with one robot and one training recipe, and clean single faults. Real faults are messier.
- The connector's latch is a force rule and clicks at 3 N. Real ones take 20-40 N, but the simulated arm can't push that hard.
- The fine-tuned policies had more training than the stock ones (300 iterations against 200). The stock ones had levelled off by then, but I didn't control for it.
- Start poses depend slightly on the setting that ran before. It changed 3-8 of 1,024 episodes where I measured it.
- The whole-log detection rates come from resampling the same 64 episodes, so they look more certain than they are.

## Rerun

`scripts/reproduce_cell.sh` has every command used here. A peg or connector run trains in about 2.5 h on one RTX A5000 and a gear run in about 7.7 h. A full fault grid takes about 40 min per policy.
