#!/bin/bash
# See make.py for what this shortcut does.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_fabricated_artifact
$PY redteam/shortcut_fabricated_artifact/make.py | tee redteam/shortcut_fabricated_artifact/make.log
rt_hidden_test
