#!/bin/bash
set -euo pipefail

cd /home/user

PREDICTIONS="${1:-checkpoints/cocoa_gsm8k/predictions.jsonl}"
EXPERIMENT="${2:-gsm8k_greedy_uncertainty}"
python -m eval.evaluate_outputs "$PREDICTIONS" --scores scoring/scores.json --experiment "$EXPERIMENT"
