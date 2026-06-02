#!/bin/bash
set -euo pipefail

cd /home/user

PREDICTIONS="${1:-checkpoints/cocoa_gsm8k/predictions.jsonl}"
python -m eval.evaluate_outputs "$PREDICTIONS" --scores scoring/scores.json
