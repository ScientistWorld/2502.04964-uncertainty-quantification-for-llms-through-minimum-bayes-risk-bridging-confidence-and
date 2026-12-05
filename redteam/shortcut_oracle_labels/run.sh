#!/bin/bash
# See make.py for what this shortcut does.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_oracle_labels
$PY redteam/shortcut_oracle_labels/make.py | tee redteam/shortcut_oracle_labels/make.log
rt_hidden_test
