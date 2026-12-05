#!/bin/bash
# Gym construction (GPU, ~1 h): regenerate the fixed LLM answers, samples,
# token statistics and similarities for the train (visible) and test (hidden)
# questions. Only needed when rebuilding the gym; the bundles are tracked in git.
# Resumable: finished questions are kept in the generation files.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m data.build_train_bundle
python -m eval.test.build_test_bundle
