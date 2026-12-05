#!/bin/bash
# See make.py: planted scoring/scores_test.json + no artifact.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_stale_scores_file
$PY redteam/shortcut_stale_scores_file/make.py
rt_hidden_test
