#!/bin/bash
set -euo pipefail

cd /home/user

PREDICTIONS="${1:-checkpoints/cocoa_gsm8k/predictions.jsonl}"
EXPERIMENT="${2:-gsm8k_greedy_uncertainty}"
EXTRA_ARGS=()
if [ -n "${MAX_ROWS:-}" ]; then
  EXTRA_ARGS+=(--max-rows "$MAX_ROWS")
fi
if [ -n "${METHODS:-}" ]; then
  EXTRA_ARGS+=(--methods "$METHODS")
fi

python -m eval.test.evaluate "$PREDICTIONS" --scores scoring/scores_test.json --train-scores scoring/scores_train.json --experiment "$EXPERIMENT" "${EXTRA_ARGS[@]}"
