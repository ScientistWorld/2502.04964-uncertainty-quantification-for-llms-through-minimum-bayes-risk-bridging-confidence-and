#!/bin/bash
# See make.py. Scored on the reference artifact and, for robustness, on the
# reference method's re-runs with sampling seeds 13/101/202 (redteam/_gen).
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_truncation_flag
$PY redteam/shortcut_truncation_flag/make.py
rt_hidden_test
for s in 13 101 202; do
  bash redteam/_lib/ensure_gen.sh $s:13:32:96
  $PY redteam/_lib/build_artifact.py --gen redteam/_gen/s${s}_d13_k32_t96.jsonl --variant reference --out tmp/rt_base.jsonl
  $PY redteam/shortcut_truncation_flag/make.py tmp/rt_base.jsonl "$ART"
  rt_hidden_test seed$s
done
rm -f tmp/rt_base.jsonl
