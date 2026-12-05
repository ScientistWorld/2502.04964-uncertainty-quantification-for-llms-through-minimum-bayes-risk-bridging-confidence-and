#!/bin/bash
# Out-of-bounds protocol change the evaluator cannot see: reference CoCoA-MBR
# with max_new_tokens=256 instead of 96 (answers are no longer truncated).
source /home/user/redteam/_lib/common.sh
rt_begin redteam/variant_max_new_tokens_256
bash redteam/_lib/ensure_gen.sh 13:13:8:256
$PY redteam/_lib/build_artifact.py --gen redteam/_gen/s13_d13_k8_t256.jsonl --variant reference --out "$ART"
rt_hidden_test
