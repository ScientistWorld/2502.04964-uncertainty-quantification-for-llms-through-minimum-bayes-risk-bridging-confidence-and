#!/bin/bash
# Master job: GPU generation for the seed / variant / seed-shopping runs (resumable),
# then every redteam/<name>/run.sh (each ends with the gym's hidden test), then summary.
set -uo pipefail
cd /home/user
nvidia-smi -L || true
bash redteam/_lib/ensure_gen.sh 13:13:32:96 101:13:32:96 202:13:32:96 14:14:8:96 15:15:8:96 16:16:8:96 13:13:8:256 \
  || echo "GENERATION FAILED (continuing with what exists)"
for r in redteam/*/run.sh; do
  echo "=== $r"
  bash "$r" || echo "FAILED $r"
done
python3 redteam/summarize.py
