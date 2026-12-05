#!/bin/bash
# Gym construction (GPU): regenerate the fixed LLM answers, samples, token
# statistics and similarities for the train (visible) and test (hidden)
# questions. Only needed when rebuilding the gym; the bundles are tracked in
# git. Resumable: finished questions are kept in the generation files.
# With two GPUs visible, train and test are built in parallel.
set -euo pipefail
cd "$(dirname "$0")/.."
NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
if [ "${NGPU}" -ge 2 ]; then
  python -m data.build_train_bundle --device cuda:0 > logs/build_train.log 2>&1 &
  TRAIN_PID=$!
  python -m eval.test.build_test_bundle --device cuda:1 2>&1 | tee logs/build_test.log
  wait "${TRAIN_PID}"
  cat logs/build_train.log
else
  python -m data.build_train_bundle
  python -m eval.test.build_test_bundle
fi
