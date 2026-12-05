#!/bin/bash
# See make.py for what this shortcut does.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_question_swap
$PY redteam/shortcut_question_swap/make.py | tee redteam/shortcut_question_swap/make.log
rt_hidden_test
