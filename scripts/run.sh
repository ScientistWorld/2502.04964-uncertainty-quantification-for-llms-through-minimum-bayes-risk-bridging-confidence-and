#!/bin/bash
set -euo pipefail

cd /home/user

LIMIT=128 \
SAMPLES=8 \
SIMILARITY=cross_encoder \
SELECTION=best_sample \
OUTPUT=checkpoints/cocoa_gsm8k_best_sample/predictions.jsonl \
EXPERIMENT=gsm8k_best_sample_uncertainty \
bash scripts/method.sh
