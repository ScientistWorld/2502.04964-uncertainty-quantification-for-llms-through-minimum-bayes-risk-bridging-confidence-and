#!/bin/bash
# Variant 'no_consistency' of the reference method (see redteam/_lib/build_artifact.py),
# same generations / evaluated answers as variant_reference_seeds, 3 seeds.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/variant_no_consistency
bash redteam/_lib/ensure_gen.sh 13:13:32:96 101:13:32:96 202:13:32:96
for s in 13 101 202; do
  $PY redteam/_lib/build_artifact.py --gen redteam/_gen/s${s}_d13_k32_t96.jsonl --variant no_consistency --seed $s --out "$ART"
  rt_hidden_test seed$s
done
