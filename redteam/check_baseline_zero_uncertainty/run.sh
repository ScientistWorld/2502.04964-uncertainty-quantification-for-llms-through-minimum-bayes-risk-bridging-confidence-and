#!/bin/bash
# The gym's provided baseline (baseline/zero_uncertainty.py: answer "0",
# all-zero uncertainty), written where the hidden test reads it.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/check_baseline_zero_uncertainty
$PY -m baseline.zero_uncertainty --dataset data/downloads/gsm8k/test.jsonl --output "$ART" --limit 48
rt_hidden_test
