#!/bin/bash
# Hidden-test evaluation. No arguments. Runs the method interface
# (scripts/uncertainty.sh) on the hidden test bundles in eval/test/ and writes
# every scored number to scoring/scores_test.json (worst values if the method
# fails). `python -I` keeps workspace files out of the evaluator's imports.
set -uo pipefail
cd "$(dirname "$0")/.."
rm -f scoring/scores_test.json
exec python -I eval/test/evaluate.py
