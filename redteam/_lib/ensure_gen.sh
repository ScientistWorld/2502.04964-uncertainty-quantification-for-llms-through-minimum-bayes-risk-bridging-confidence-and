#!/bin/bash
# ensure_gen.sh CFG [CFG ...]   CFG = sample_seed:data_seed:K:max_new_tokens
# Generates (GPU) every config whose redteam/_gen file is missing or incomplete.
set -euo pipefail
cd /home/user
need=()
for cfg in "$@"; do
  IFS=: read -r s d k t <<< "$cfg"
  f="redteam/_gen/s${s}_d${d}_k${k}_t${t}.jsonl"
  n=0
  if [ -f "$f" ]; then n=$(grep -c . "$f" || true); fi
  if [ "$n" -lt 48 ]; then need+=("$cfg"); fi
done
if [ "${#need[@]}" -gt 0 ]; then
  cfgs=$(IFS=,; echo "${need[*]}")
  echo "[ensure_gen] generating: $cfgs"
  python3 redteam/_lib/gen_samples.py --configs "$cfgs" --limit 48
fi
