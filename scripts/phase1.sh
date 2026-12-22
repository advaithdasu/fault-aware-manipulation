#!/usr/bin/env bash
# Expert check and clean datasets: state data on GPU 0, camera data on GPU 1.
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=yes
mkdir -p results/scan

(
  export CUDA_VISIBLE_DEVICES=0
  python -m study.collect --expert-eval 200 --seed 5000 --device cuda:0 --out results/expert_eval.json
  python -m study.collect --episodes 500 --num-envs 64 --seed 1000 --device cuda:0 --out data/clean_state
  python -m study.check_dataset data/clean_state --out results/g1_clean_state.json
  python -m epcheck.cli scan data/clean_state --out results/scan/clean_state.json --quiet
) &
(
  export CUDA_VISIBLE_DEVICES=1
  python -m study.collect --cameras --episodes 300 --num-envs 32 --seed 1500 --device cuda:0 --out data/clean_vision
  python -m study.check_dataset data/clean_vision --video-episodes 30 --out results/g1_clean_vision.json
  python -m epcheck.cli scan data/clean_vision --out results/scan/clean_vision.json --quiet
) &
wait
python scripts/scan_summary.py results/scan/clean_state.json results/scan/clean_vision.json --out results/clean_scans.json
