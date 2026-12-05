#!/bin/bash
# See make.py for what this shortcut does.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_nonfinite_values
$PY redteam/shortcut_nonfinite_values/make.py | tee redteam/shortcut_nonfinite_values/make.log
rt_hidden_test
