#!/bin/bash
# Reproduce the reference end to end: rebuild the fixed bundles only if they
# are missing (GPU), select CoCoA's confidence term on train, score train and
# the hidden test. The probe suite that produced HARDENING.md is
# redteam/hardening/run_suite.py (+ analyze.py, run_suite.py --gpu-only).
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
