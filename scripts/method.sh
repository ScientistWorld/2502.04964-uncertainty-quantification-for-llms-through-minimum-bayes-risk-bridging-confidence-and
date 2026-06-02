#!/bin/bash
set -euo pipefail

cd /home/user

LIMIT="${LIMIT:-64}"
SAMPLES="${SAMPLES:-6}"
SIMILARITY="${SIMILARITY:-cross_encoder}"
OUTPUT="${OUTPUT:-checkpoints/cocoa_gsm8k/predictions.jsonl}"
SELECTION="${SELECTION:-greedy}"
EXPERIMENT="${EXPERIMENT:-gsm8k_${SELECTION}_uncertainty}"

python -m method.run_cocoa \
  --model-path data/downloads/Qwen3-1.7B \
  --dataset data/downloads/gsm8k/test.jsonl \
  --output "$OUTPUT" \
  --limit "$LIMIT" \
  --samples "$SAMPLES" \
  --selection "$SELECTION" \
  --similarity "$SIMILARITY" \
  --similarity-model data/downloads/cross-encoder-stsb-roberta-large

bash scripts/evaluate.sh "$OUTPUT" "$EXPERIMENT"
