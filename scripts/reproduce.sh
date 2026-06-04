#!/bin/bash
set -euo pipefail

cd /home/user

LIMIT=48 \
SAMPLES=6 \
SIMILARITY=cross_encoder \
SELECTION=greedy \
OUTPUT=checkpoints/cocoa_gsm8k/predictions.jsonl \
EXPERIMENT=gsm8k_greedy_uncertainty \
MAX_NEW_TOKENS=96 \
REPLACE=1 \
bash scripts/method.sh

LIMIT=48 \
SAMPLES=8 \
SIMILARITY=cross_encoder \
SELECTION=best_sample \
OUTPUT=checkpoints/cocoa_gsm8k_best_sample/predictions.jsonl \
EXPERIMENT=gsm8k_best_sample_uncertainty \
MAX_NEW_TOKENS=96 \
bash scripts/method.sh

LIMIT=48 \
SAMPLES=8 \
SIMILARITY=cross_encoder \
SELECTION=mbr \
OUTPUT=checkpoints/cocoa_gsm8k_mbr/predictions.jsonl \
EXPERIMENT=gsm8k_mbr_uncertainty \
MAX_NEW_TOKENS=96 \
bash scripts/method.sh
