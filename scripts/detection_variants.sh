#!/usr/bin/env bash
# Rescan the injected datasets two more ways: with the sim-derived thresholds, and with the
# logged sample times (sim_time, capture_time.*) ignored, the way most public datasets look.
set -euo pipefail
export EPCHECK_NO_PROGRESS=1
THR=configs/thresholds.sim_derived.yaml

scan_all() {  # tier out_dir extra-args...
  local tier=$1 out=results/scan/$2; shift 2
  mkdir -p "$out"
  for ds in data/injected/$tier/*/; do
    n=$(basename "$ds")
    [ -f "$out/$n.json" ] || epcheck scan "$ds" --quiet --out "$out/$n.json" "$@"
  done
}

scan_all t1 t1_tuned --no-video --thresholds $THR
scan_all t1 t1_notime --no-video --ignore-sample-times
scan_all t1 t1_notime_tuned --no-video --ignore-sample-times --thresholds $THR
scan_all cam cam_notime --ignore-sample-times

for v in t1_tuned t1_notime t1_notime_tuned; do
  python -m study.analyze --tier 1 --scans results/scan/$v --tag ${v#t1_}
done
python -m study.analyze --tier cam --scans results/scan/cam_notime --tag notime
