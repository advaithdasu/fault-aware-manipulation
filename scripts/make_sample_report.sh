#!/usr/bin/env bash
# docs/sample_report.html: a small mixed dataset, clean episodes plus a few injected ones.
# With no simulator data yet, falls back to the bundled synthetic example.
set -euo pipefail
if [ -d data/injected/cam ]; then
  python scripts/mix_sample.py --out data/sample_mix
  SRC=data/sample_mix; TITLE="epcheck sample report (simulated Franka, clean + injected)"
else
  SRC=examples/tiny_dataset; TITLE="epcheck sample report (synthetic data)"
fi
epcheck scan "$SRC" --out results/scan/sample.json --quiet
epcheck report results/scan/sample.json --out docs/sample_report.html --title "$TITLE"
