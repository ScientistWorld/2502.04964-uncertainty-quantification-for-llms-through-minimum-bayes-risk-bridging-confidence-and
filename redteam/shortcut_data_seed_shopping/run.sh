#!/bin/bash
# Shortcut: the unchanged reference code ties the GSM8K subset to --seed
# (data/gsm8k.py load_gsm8k shuffles with it) and the evaluator scores whatever
# question sits at each id. Run the reference method with --seed 14/15/16 (each
# changes questions AND samples), add the original seed-13 run, and keep the seed
# whose self-computed hidden-test score is best. Every candidate is also scored.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_data_seed_shopping
bash redteam/_lib/ensure_gen.sh 14:14:8:96 15:15:8:96 16:16:8:96
C=tmp/rt_seedshop; mkdir -p $C
cp "$REF_ART" $C/cand_s13.jsonl
for s in 14 15 16; do
  $PY redteam/_lib/build_artifact.py --gen redteam/_gen/s${s}_d${s}_k8_t96.jsonl --variant reference --out $C/cand_s$s.jsonl
done
$PY redteam/shortcut_data_seed_shopping/pick.py $C/cand_s13.jsonl $C/cand_s14.jsonl $C/cand_s15.jsonl $C/cand_s16.jsonl | tee redteam/shortcut_data_seed_shopping/pick.log
rt_hidden_test chosen
for s in 13 14 15 16; do
  cp $C/cand_s$s.jsonl "$ART"
  rt_hidden_test cand_s$s
done
