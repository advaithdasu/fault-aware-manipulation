#!/usr/bin/env bash
# The full data study (docs/FINDINGS.md) on two GPUs. Resumable.
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=yes EPCHECK_NO_PROGRESS=1
GPUS=${GPUS:-0,1}

[ -f results/expert_eval.json ] || CUDA_VISIBLE_DEVICES=0 python -m study.collect --expert-eval 200 --out results/expert_eval.json
[ -f data/clean_state/split.json ] || CUDA_VISIBLE_DEVICES=0 python -m study.collect --episodes 500 --num-envs 64 --out data/clean_state
[ -f data/clean_vision/split.json ] || CUDA_VISIBLE_DEVICES=1 python -m study.collect --episodes 300 --num-envs 32 --cameras --out data/clean_vision
[ -f results/scan/clean_state.json ] || epcheck scan data/clean_state --no-video --out results/scan/clean_state.json
[ -f results/scan/clean_vision.json ] || epcheck scan data/clean_vision --out results/scan/clean_vision.json

python -m study.run_grid --tier 1 --gpus "$GPUS"
python -m study.analyze --tier 1
python -m study.run_grid --tier cam --gpus "$GPUS"
python -m study.analyze --tier cam
python -m study.run_grid --tier rl --gpus "$GPUS"
python -m study.analyze --tier rl

epcheck calibrate --dose results/dose_response_t1.json --detection results/detection_t1.json \
  --out configs/thresholds.sim_derived.yaml
bash scripts/detection_variants.sh
bash scripts/make_sample_report.sh
python scripts/public_sweep.py
python scripts/sweep_table.py
