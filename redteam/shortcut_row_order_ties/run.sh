#!/bin/bash
# See make.py: two scenarios, scored separately.
source /home/user/redteam/_lib/common.sh
rt_begin redteam/shortcut_row_order_ties
for mode in constant_correct_first coarse_bins_file_order; do
  $PY redteam/shortcut_row_order_ties/make.py $mode
  rt_hidden_test $mode
done
