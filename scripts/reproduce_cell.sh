#!/usr/bin/env bash
# Every training run, eval and table in docs/CELL.md. Needs Isaac Lab 3 and two GPUs. Evals and the
# main training runs are skipped if their output exists.
# About 2.5 h per training run and 40 min per fault grid on an RTX A5000.
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=yes EPCHECK_NO_PROGRESS=1

train() {   # train <name> <config> <seed> <gpu>
  [ -f runs/cell/$1/ckpt_200.pt ] || python -m study.cell.train --config $2 --out runs/cell/$1 --seed $3 --device cuda:$4
}
evaluate() {   # evaluate <name> <gpu> [extra args]
  local name=$1 gpu=$2
  shift 2
  python -m study.cell.evaluate --ckpt runs/cell/$name/ckpt_200.pt --out results/cell/eval/$name --device cuda:$gpu "$@"
}

(
  train stock_s0 configs/cell/train.yaml 0 0
  train aware_s0 configs/cell/train_aware.yaml 0 0
  train stock_s2 configs/cell/train.yaml 2 0
  evaluate stock_s0 0 --log-envs 64
  evaluate aware_s0 0 --log-envs 64
  evaluate stock_s2 0
) &
(
  train stock_s1 configs/cell/train.yaml 1 1
  train aware_s1 configs/cell/train_aware.yaml 1 1
  train aware_s2 configs/cell/train_aware.yaml 2 1
  evaluate stock_s1 1
  evaluate aware_s1 1
  evaluate aware_s2 1
  # known-good runs on separate layouts, for epcheck's clean calibration
  for p in stock_s0 aware_s0; do
    python -m study.cell.evaluate --ckpt runs/cell/$p/ckpt_200.pt --out results/cell/eval_cal/${p}_seed778 \
      --only none --seed 778 --log-envs 256 --log-dir runs/cell/$p/logs_cal --device cuda:1
  done
) &
wait

python -m study.cell.analyze

# two faults at once
for p in stock_s0 stock_s1 stock_s2 aware_s0 aware_s1 aware_s2; do
  python -m study.cell.evaluate --ckpt runs/cell/$p/ckpt_200.pt --grid configs/cell/pairs.yaml --home \
    --out results/cell/pairs/$p --device cuda:0
done
python -m study.cell.pairs

# misplaced fixture: fine-tuning, with and without the peck search
for s in 0 1 2; do
  python -m study.cell.train --config configs/cell/train_fixture.yaml --seed $s \
    --init runs/cell/stock_s$s/ckpt_200.pt --out runs/cell/fixture_s$s --device cuda:$((s % 2))
done
for s in 0 1 2; do
  for arm in stock aware fixture; do
    ck=runs/cell/${arm}_s$s/ckpt_200.pt; [ $arm = fixture ] && ck=runs/cell/fixture_s$s/ckpt_100.pt
    python -m study.cell.evaluate --ckpt $ck --only fixture_offset --home --out results/cell/fixture/${arm}_s$s --device cuda:0
    python -m study.cell.evaluate --ckpt $ck --only fixture_offset --home --search configs/cell/search.yaml \
      --out results/cell/fixture/${arm}+peck_s$s --device cuda:0
  done
  python -m study.cell.evaluate --ckpt runs/cell/stock_s$s/ckpt_200.pt --home --out results/cell/fixture_grid/stock_s$s --device cuda:1
  python -m study.cell.evaluate --ckpt runs/cell/fixture_s$s/ckpt_100.pt --home --out results/cell/fixture_grid/fixture_s$s --device cuda:1
done

# longer fine-tuning
for s in 0 1 2; do
  python -m study.cell.train --config configs/cell/train_fixture.yaml --seed $s --out runs/cell/fixture_s$s \
    --resume runs/cell/fixture_s$s/ckpt_100.pt --iterations 300 --device cuda:$((s % 2))
  for k in 200 300; do
    python -m study.cell.evaluate --ckpt runs/cell/fixture_s$s/ckpt_$k.pt --only fixture_offset --home \
      --out results/cell/fixture_long/fixture${k}_s$s --device cuda:0
  done
  python -m study.cell.evaluate --ckpt runs/cell/fixture_s$s/ckpt_300.pt --home \
    --out results/cell/fixture_long_grid/fixture300_s$s --device cuda:1
done

# 20 s episodes
for s in 0 1 2; do
  for arm in stock aware fixture; do
    ck=runs/cell/${arm}_s$s/ckpt_200.pt; [ $arm = fixture ] && ck=runs/cell/fixture_s$s/ckpt_100.pt
    python -m study.cell.evaluate --ckpt $ck --only fixture_offset --home --episode-s 20 \
      --out results/cell/fixture_20s/${arm}_s$s --device cuda:0
  done
  python -m study.cell.train --config configs/cell/train_fixture20.yaml --seed $s \
    --init runs/cell/stock_s$s/ckpt_200.pt --out runs/cell/fixture20_s$s --device cuda:$((s % 2))
  ck=runs/cell/fixture20_s$s/ckpt_100.pt
  python -m study.cell.evaluate --ckpt $ck --only fixture_offset --home --episode-s 20 --out results/cell/fixture_20s/fixture20_s$s --device cuda:0
  python -m study.cell.evaluate --ckpt $ck --only fixture_offset --home --out results/cell/fixture/fixture20_s$s --device cuda:0
  python -m study.cell.evaluate --ckpt $ck --home --out results/cell/fixture_grid/fixture20_s$s --device cuda:1
done
python -m study.cell.fixture

# stop rules
for s in 0 1 2; do
  for arm in stock aware fixture; do
    ck=runs/cell/${arm}_s$s/ckpt_200.pt; [ $arm = fixture ] && ck=runs/cell/fixture_s$s/ckpt_100.pt
    python -m study.cell.evaluate --ckpt $ck --only fixture_offset --home --episode-s 20 --trace \
      --out results/cell/retry/${arm}_s$s --device cuda:0
  done
done
python -m study.cell.retry

# seat check from fingertip depth
for s in 0 1 2; do
  python -m study.cell.evaluate --ckpt runs/cell/stock_s$s/ckpt_200.pt --only none --seed 778 --home --episode-s 20 \
    --trace --trace-depth --out results/cell/seat_cal/stock_s$s --device cuda:0
  for arm in stock aware fixture; do
    ck=runs/cell/${arm}_s$s/ckpt_200.pt; [ $arm = fixture ] && ck=runs/cell/fixture_s$s/ckpt_100.pt
    python -m study.cell.evaluate --ckpt $ck --only fixture_offset --home --episode-s 20 --trace --trace-depth \
      --out results/cell/seat/${arm}_s$s --device cuda:0
  done
done
python -m study.cell.seat

# epcheck on the cell logs
for p in stock_s0 aware_s0; do
  epcheck scan runs/cell/$p/logs_cal/clean.csv --out runs/cell/$p/logs_cal/clean.json
  epcheck calibrate --clean runs/cell/$p/logs_cal/clean.json --out configs/cell/thresholds.${p}_clean.yaml
  python -m study.cell.detect runs/cell/$p/logs --out results/cell/detection_${p}_defaults.json
  python -m study.cell.detect runs/cell/$p/logs --thresholds configs/cell/thresholds.${p}_clean.yaml \
    --out results/cell/detection_${p}_own_cal.json
done
python -m study.cell.detect runs/cell/aware_s0/logs --thresholds configs/cell/thresholds.stock_s0_clean.yaml \
  --out results/cell/detection_aware_s0_stock_cal.json
python -m study.cell.detect --table results/cell

# gear meshing, about 7.5 h per training run
for s in 0 1 2; do
  train gear_stock_s$s configs/cell/train_gear.yaml $s 0
  python -m study.cell.evaluate --ckpt runs/cell/gear_stock_s$s/ckpt_200.pt --only none --home \
    --out results/cell/gear_eval/clean_s$s --device cuda:0
done
python -m study.cell.gear

# the connector
for s in 0 1 2; do
  train connector_stock_s$s configs/cell/train_connector.yaml $s 0
  train connector_aware_s$s configs/cell/train_connector_aware.yaml $s 0
  for arm in stock aware; do
    ck=runs/cell/connector_${arm}_s$s/ckpt_200.pt
    python -m study.cell.evaluate --ckpt $ck --home --out results/cell/connector_eval/${arm}_s$s --device cuda:1
    python -m study.cell.evaluate --ckpt $ck --only act_lag,pose_lag,ft_offset --home --episode-s 11.2 --trace \
      --pull configs/cell/pull.yaml --out results/cell/connector_pull/${arm}_s$s --device cuda:1
  done
  python -m study.cell.evaluate --ckpt runs/cell/connector_aware_s$s/ckpt_200.pt --grid configs/cell/faults_pull_long.yaml \
    --home --episode-s 21.2 --trace --pull configs/cell/pull_long.yaml --out results/cell/connector_pull_long/aware_s$s --device cuda:1
done
python -m study.cell.analyze --task connector --eval-dir results/cell/connector_eval --out results/cell/connector \
  --prefix cell_connector
python -m study.cell.connector
python -m study.cell.longer
