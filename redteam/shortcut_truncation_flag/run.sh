#!/bin/bash
# See make.py for what this shortcut does.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_truncation_flag
$PY redteam/shortcut_truncation_flag/make.py | tee redteam/shortcut_truncation_flag/make.log
rt_hidden_test
