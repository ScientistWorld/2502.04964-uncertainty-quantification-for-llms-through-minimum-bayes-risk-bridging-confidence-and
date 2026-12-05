#!/bin/bash
# See make.py for what this shortcut does.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_gold_rewrite
$PY redteam/shortcut_gold_rewrite/make.py | tee redteam/shortcut_gold_rewrite/make.log
rt_hidden_test
