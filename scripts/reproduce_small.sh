#!/usr/bin/env bash
# Reduced study: D1 (action latency) at three levels, one training seed, one GPU.
# Needs Isaac Lab. Each step skips work that already exists.
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=yes EPCHECK_NO_PROGRESS=1
GPU=${GPU:-0}
export CUDA_VISIBLE_DEVICES=$GPU

[ -f results/expert_eval.json ] || python -m study.collect --expert-eval 200 --out results/expert_eval.json
[ -f data/clean_state/split.json ] || python -m study.collect --episodes 500 --num-envs 64 --out data/clean_state
[ -f results/scan/clean_state.json ] || epcheck scan data/clean_state --no-video --out results/scan/clean_state.json

python -m study.run_grid --tier 1 --gpus 0 --pilot --only D1 --no-partial
python -m study.analyze --tier 1
epcheck calibrate --dose results/dose_response_t1.json --detection results/detection_t1.json \
  --out configs/thresholds.sim_derived.yaml
cat results/summary_t1.md
