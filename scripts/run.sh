#!/bin/bash
set -euo pipefail

cd /home/user

LIMIT=64 \
SAMPLES=8 \
SIMILARITY=cross_encoder \
SELECTION=mbr \
OUTPUT=checkpoints/cocoa_gsm8k_mbr/predictions.jsonl \
EXPERIMENT=gsm8k_mbr_uncertainty \
bash scripts/method.sh
