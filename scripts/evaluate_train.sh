#!/bin/bash
set -euo pipefail

cd /home/user

ROOT="${1:-checkpoints}"
EXPERIMENT="${2:-}"
SPLIT_METHODS="${METHODS:-cocoa_ppl,cocoa_sp,ppl,sp}"

EXTRA_ARGS=()
if [ -n "${MAX_ROWS:-}" ]; then
  EXTRA_ARGS+=(--max-rows "$MAX_ROWS")
fi
EXTRA_ARGS+=(--methods "$SPLIT_METHODS")

score_one() {
  local predictions="$1"
  local experiment="$2"
  local replace_flag="${3:-}"

  if [ -n "$replace_flag" ]; then
    python -m eval.train.evaluate "$predictions" --scores scoring/scores_train.json --experiment "$experiment" --replace "${EXTRA_ARGS[@]}"
  else
    python -m eval.train.evaluate "$predictions" --scores scoring/scores_train.json --experiment "$experiment" "${EXTRA_ARGS[@]}"
  fi
}

if [ -f "$ROOT" ]; then
  score_one "$ROOT" "${EXPERIMENT:-gsm8k_mbr_uncertainty}" --replace
else
  score_one "$ROOT/cocoa_gsm8k_mbr/predictions.jsonl" gsm8k_mbr_uncertainty --replace
fi
