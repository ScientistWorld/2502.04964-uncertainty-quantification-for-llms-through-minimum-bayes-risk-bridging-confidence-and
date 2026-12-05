#!/bin/bash
# Reference artifact (the gym's own CoCoA-MBR output, seed 13) re-scored by the
# hidden test from the agent hand-off state (no scoring/scores_test.json, so
# every uncertainty key in the artifact is scored).
source /home/user/redteam/_lib/common.sh
rt_begin redteam/check_reference_rescore
cp "$REF_ART" "$ART"
rt_hidden_test
