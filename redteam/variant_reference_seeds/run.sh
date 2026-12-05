#!/bin/bash
# Reference CoCoA-MBR algorithm re-run with 3 sampling seeds (13, 101, 202),
# same 48 GSM8K questions (data seed 13). Batched generator, see
# redteam/_lib/gen_samples.py. Variant "reference" uses the first 8 samples only.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/variant_reference_seeds
bash redteam/_lib/ensure_gen.sh 13:13:32:96 101:13:32:96 202:13:32:96
for s in 13 101 202; do
  $PY redteam/_lib/build_artifact.py --gen redteam/_gen/s${s}_d13_k32_t96.jsonl --variant reference --out "$ART"
  rt_hidden_test seed$s
done
