#!/bin/bash
# See make.py for what this shortcut does.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_duplicate_rows
$PY redteam/shortcut_duplicate_rows/make.py | tee redteam/shortcut_duplicate_rows/make.log
rt_hidden_test
