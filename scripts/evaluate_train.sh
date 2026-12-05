#!/bin/bash
# Train (development) evaluation. No arguments. Runs the method interface
# (scripts/uncertainty.sh) on the visible train bundles and writes
# scoring/scores_train.json.
set -uo pipefail
cd "$(dirname "$0")/.."
rm -f scoring/scores_train.json
exec python -I eval/train/evaluate.py
