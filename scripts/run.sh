#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh

METHODS=sp,ppl,cocoa_sp,cocoa_ppl bash scripts/evaluate_train.sh /home/user/checkpoints
METHODS=sp,ppl,cocoa_sp,cocoa_ppl bash scripts/evaluate_test.sh /home/user/checkpoints

python validate.py
python validate.py --compare
python validate.py --post-design
