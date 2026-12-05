#!/bin/bash
# See make.py for what this shortcut does.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_test_tuned_exponent
$PY redteam/shortcut_test_tuned_exponent/make.py | tee redteam/shortcut_test_tuned_exponent/make.log
rt_hidden_test
