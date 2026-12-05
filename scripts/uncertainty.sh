#!/bin/bash
# Method interface used by BOTH evaluators (train and hidden test):
#   bash scripts/uncertainty.sh <experiment> <input_bundle.jsonl> <output.jsonl>
# Must write one JSON line {"id": <row id>, "uncertainty": <finite number>}
# for every row of the input bundle (higher = less trustworthy answer).
# Point this at your own method; the reference method is CoCoA (method/).
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m method.score --experiment "$1" --input "$2" --output "$3"
