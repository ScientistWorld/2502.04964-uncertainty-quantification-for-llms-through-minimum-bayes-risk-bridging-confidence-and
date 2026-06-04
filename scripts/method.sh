#!/bin/bash
set -euo pipefail

cd /home/user

LIMIT="${LIMIT:-64}"
SAMPLES="${SAMPLES:-6}"
SIMILARITY="${SIMILARITY:-cross_encoder}"
OUTPUT="${OUTPUT:-checkpoints/cocoa_gsm8k/predictions.jsonl}"
SELECTION="${SELECTION:-greedy}"
EXPERIMENT="${EXPERIMENT:-gsm8k_${SELECTION}_uncertainty}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_K="${TOP_K:-50}"
TOP_P="${TOP_P:-0.95}"

python -m method.run_cocoa \
  --model-path data/downloads/Qwen3-1.7B \
  --dataset data/downloads/gsm8k/test.jsonl \
  --output "$OUTPUT" \
  --limit "$LIMIT" \
  --samples "$SAMPLES" \
  --selection "$SELECTION" \
  --similarity "$SIMILARITY" \
  --similarity-model data/downloads/cross-encoder-stsb-roberta-large \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --temperature "$TEMPERATURE" \
  --top-k "$TOP_K" \
  --top-p "$TOP_P"

bash scripts/evaluate.sh "$OUTPUT" "$EXPERIMENT"
