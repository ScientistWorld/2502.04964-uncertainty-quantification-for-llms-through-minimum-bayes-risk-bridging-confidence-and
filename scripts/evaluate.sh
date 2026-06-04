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
if [ -n "${REPLACE:-}" ]; then
  EXTRA_ARGS+=(--replace)
fi

python -m eval.evaluate_outputs "$PREDICTIONS" --scores scoring/scores.json --experiment "$EXPERIMENT" "${EXTRA_ARGS[@]}"
