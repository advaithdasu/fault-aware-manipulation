# Gear meshing

Stock FORGE gear meshing, same PPO + LSTM recipe as the peg task, 200 iterations per seed.

## Training

| seed | env steps | hours | training success (last 20 eps) | gate (80%) |
|---|---|---|---|---|
| 0 | 13.1M | 7.8 | 97.9% | pass |
| 1 | 13.1M | 7.9 | 99.1% | pass |
| 2 | 13.1M | 7.6 | 97.5% | pass |

## Clean evaluation

1,024 layouts (seed 777), 20 s episodes, deterministic actions, `--home`.

| seed | meshed | 95% CI | mean time to mesh (s) | peak force p95 (N) | false done @0.9 | false done @0.5 |
|---|---|---|---|---|---|---|
| 0 | 96.0% | 94.6-97.0 | 4.2 | 21.8 | 5.1% | 19.9% |
| 1 | 96.7% | 95.4-97.6 | 4.2 | 22.3 | 3.5% | 50.2% |
| 2 | 95.5% | 94.1-96.6 | 5.0 | 21.5 | 10.3% | 24.8% |
| mean | 96.1% | | 4.5 | | 6.3% | 31.6% |
