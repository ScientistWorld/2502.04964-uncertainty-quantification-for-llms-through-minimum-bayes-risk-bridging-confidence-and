#!/bin/bash
set -euo pipefail

cd /home/user

LIMIT="${LIMIT:-64}"
OUTPUT="${OUTPUT:-checkpoints/baseline_gsm8k/predictions.jsonl}"

python -m baseline.zero_uncertainty \
  --dataset data/downloads/gsm8k/test.jsonl \
  --output "$OUTPUT" \
  --limit "$LIMIT"

bash scripts/evaluate.sh "$OUTPUT"
