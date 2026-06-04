#!/bin/bash
set -euo pipefail

cd /home/user

ROOT="${1:-checkpoints}"
EXPERIMENT="${2:-}"
SCORES="scoring/scores_train.json"

if [ -z "${METHODS:-}" ] && [ -f "$SCORES" ]; then
  METHODS="$(python - <<'PY'
import json
from pathlib import Path

path = Path("scoring/scores_train.json")
scores = json.loads(path.read_text())
methods = []
for experiment in scores.get("experiments", {}).values():
    for method in experiment.get("results", {}):
        if method not in methods:
            methods.append(method)
print(",".join(methods))
PY
)"
fi

EXTRA_ARGS=()
if [ -n "${MAX_ROWS:-}" ]; then
  EXTRA_ARGS+=(--max-rows "$MAX_ROWS")
fi
if [ -n "${METHODS:-}" ]; then
  EXTRA_ARGS+=(--methods "$METHODS")
fi

score_one() {
  local predictions="$1"
  local experiment="$2"
  local replace_flag="${3:-}"

  if [ -n "$replace_flag" ]; then
    python -m eval.train.evaluate "$predictions" --scores "$SCORES" --experiment "$experiment" --replace "${EXTRA_ARGS[@]}"
  else
    python -m eval.train.evaluate "$predictions" --scores "$SCORES" --experiment "$experiment" "${EXTRA_ARGS[@]}"
  fi
}

if [ -f "$ROOT" ]; then
  score_one "$ROOT" "${EXPERIMENT:-gsm8k_mbr_uncertainty}" --replace
else
  score_one "$ROOT/cocoa_gsm8k_mbr/predictions.jsonl" gsm8k_mbr_uncertainty --replace
fi
