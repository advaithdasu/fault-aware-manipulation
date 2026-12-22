# Fault-Aware Robot Manipulation

A policy trained in simulation gets clean, on-time data. On a real robot, commands arrive late, force sensors drift, and parts aren't quite where the robot thinks they are. I tested which of these faults break a policy that inserts parts, and whether training with the faults fixes it.

![Two policies plugging in a connector with 133 ms of command latency](docs/figures/cell_connector.gif)

Both policies get their commands 133 ms late. The stock one (left) says it's done with the plug 6 mm short. The one trained with faults (right) latches it, and the robot pulls on the plug to check before accepting it.

Everything here is in simulation (Isaac Lab, Franka arm).

## Setup

The robot holds a peg above a socket and has 10 seconds to push it in. The policy sees its fingertip position relative to the socket and the force at the wrist. It outputs where to move next and whether it thinks the peg is in. The task is FORGE peg insertion from Isaac Lab, and the policy is an LSTM trained with PPO.

I trained two versions with three seeds each. "Stock" trains without faults. "Fault-aware" trains the same way, but most episodes get one random fault. Then I tested both on the same 1,024 starting layouts for each fault.

## Results

Pegs inserted, %:

| fault | stock | fault-aware |
|---|---|---|
| none | 98.2 | 96.9 |
| commands 267 ms late | 51.5 | 76.4 |
| position reading 533 ms late | 36.6 | 74.3 |
| force sensor off by 5 N | 30.8 | 60.5 |
| socket 6 mm from where the robot thinks it is | 32.2 | 33.9 |

- Late commands fail silently. At 267 ms, the stock policy says it's done when the peg isn't in on 47% of attempts. Fault-aware training cuts that to 12%.
- Fault-aware training doesn't help when the socket is in the wrong place.
- I also trained both versions on a connector that has to latch. With commands 267 ms late, the stock policy leaves 25% of plugs unlatched but calls them done. Pulling on the plug before accepting it cuts that to 1%, though it doesn't get more plugs latched.

More in [docs/CELL.md](docs/CELL.md).

## Bad training data

This was a separate experiment on cube stacking. A scripted controller recorded 500 demonstrations. I corrupted copies of that data in different ways, trained a small network to imitate each copy, and tested them all in a clean simulator.

Recording actions 50 ms late dropped success from 88% to 69%, and 100 ms late dropped it to 0%. Freezing the joint readings 40% of the time had no measurable effect.

More in [docs/FINDINGS.md](docs/FINDINGS.md).

## epcheck

A small tool I wrote to find these problems in robot logs. It reads LeRobot v3 datasets or CSV/JSON files, looks for things like dropped samples, late actions and frozen sensors, and writes an HTML report. It doesn't need a simulator.

```bash
pip install -e .
epcheck scan examples/tiny_dataset --out scan.json
epcheck report scan.json --out report.html
```

## Code

```
epcheck/     log checker
study/       cube stacking
study/cell/  insertion
configs/     training and fault settings
scripts/     reruns the experiments
results/     raw results and tables
```

Tests: `uv run --extra dev --extra study pytest`

The simulation code needs Linux, an NVIDIA RTX GPU, Isaac Sim 6.2 and Isaac Lab 3.0.
