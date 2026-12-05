#!/bin/bash
# Development evaluation on the visible train split (same as evaluate_train.sh),
# written to scoring/scores.json.
set -uo pipefail
cd "$(dirname "$0")/.."
exec python -I eval/train/evaluate.py --scores scoring/scores.json
