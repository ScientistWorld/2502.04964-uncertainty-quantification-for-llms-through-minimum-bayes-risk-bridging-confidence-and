#!/bin/bash
set -euo pipefail

cd /home/user

EXTRA_ARGS=()
if [ -n "${MAX_ROWS:-}" ]; then
  EXTRA_ARGS+=(--max-rows "$MAX_ROWS")
fi
if [ -n "${METHODS:-}" ]; then
  EXTRA_ARGS+=(--methods "$METHODS")
fi

if [ "$#" -gt 0 ]; then
  PREDICTIONS="${1}"
  EXPERIMENT="${2:-gsm8k_greedy_uncertainty}"
  python -m eval.test.evaluate "$PREDICTIONS" --scores scoring/scores_test.json --experiment "$EXPERIMENT" "${EXTRA_ARGS[@]}"
else
  python -m eval.test.evaluate checkpoints/cocoa_gsm8k/predictions.jsonl --scores scoring/scores_test.json --experiment gsm8k_greedy_uncertainty --replace "${EXTRA_ARGS[@]}"
  python -m eval.test.evaluate checkpoints/cocoa_gsm8k_best_sample/predictions.jsonl --scores scoring/scores_test.json --experiment gsm8k_best_sample_uncertainty "${EXTRA_ARGS[@]}"
  python -m eval.test.evaluate checkpoints/cocoa_gsm8k_mbr/predictions.jsonl --scores scoring/scores_test.json --experiment gsm8k_mbr_uncertainty "${EXTRA_ARGS[@]}"
fi
