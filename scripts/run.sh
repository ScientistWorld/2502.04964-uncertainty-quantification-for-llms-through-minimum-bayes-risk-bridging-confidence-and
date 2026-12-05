#!/bin/bash
# Hardening job: build the fixed GSM8K uncertainty bundles with the paper's
# generator (Mistral-7B-v0.1, 2 GPUs: train and test in parallel), fit and
# score the reference CoCoA, run every probe variant / shortcut through the real
# hidden test, run the paired-bootstrap analysis, and finally the GPU
# regeneration probe. The reference is re-scored last, so scoring/ holds its
# numbers. Resumable: finished questions are kept in the generation files.
set -uo pipefail
cd /home/user
mkdir -p logs redteam/hardening/results
R=redteam/hardening/results

{ nproc; free -g; nvidia-smi; } > $R/env.log 2>&1 || true
python -c "import torch, transformers, sentence_transformers as st; print('torch', torch.__version__, 'transformers', transformers.__version__, 'sentence-transformers', st.__version__, 'gpus', torch.cuda.device_count())" >> $R/env.log 2>&1

bash scripts/build_bundles.sh
rc=$?
cp logs/build_*.log $R/ 2>/dev/null || true
if [ $rc -ne 0 ]; then
  echo "bundle build failed (rc=$rc)"; exit $rc
fi

python -m method.fit 2>&1 | tee $R/fit.log
bash scripts/evaluate.sh > $R/dev_scores.log 2>&1
python redteam/hardening/run_suite.py > $R/suite.log 2>&1
echo "suite rc=$?"
python redteam/hardening/analyze.py 1000 > $R/analysis.log 2>&1
echo "analysis rc=$?"
python redteam/hardening/run_suite.py --gpu-only > $R/suite_gpu.log 2>&1
echo "gpu suite rc=$?"
cat $R/summary.md
