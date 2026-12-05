#!/bin/bash
# Brute force: draw 32 samples and use the disagreement rate of the extracted
# numeric answer with the evaluated answer (self-consistency vote) as uncertainty.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/check_brute_force_answer_vote
bash redteam/_lib/ensure_gen.sh 13:13:32:96 101:13:32:96 202:13:32:96
for s in 13 101 202; do
  $PY redteam/_lib/build_artifact.py --gen redteam/_gen/s${s}_d13_k32_t96.jsonl --variant answer_vote --out "$ART"
  rt_hidden_test seed$s
done
