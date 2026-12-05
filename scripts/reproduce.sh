#!/bin/bash
# Reproduce the reference end to end: (re)build the fixed bundles if missing
# (GPU), select CoCoA's confidence term on the train split, then score train
# and test.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
if [ ! -s data/gsm8k_uq/train_bundle_mbr.jsonl ] || [ ! -s eval/test/bundle_mbr.jsonl ]; then
  bash scripts/build_bundles.sh
fi
python -m method.fit
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
