#!/bin/bash
# Shared helpers for redteam run.sh scripts.
#
# Every run.sh: (1) emulates the hand-off state a future agent leaves behind
# (the agent never had scoring/scores_test.json; checkpoints/ holds whatever the
# agent's method wrote), (2) puts its method's artifact in place, (3) runs the
# gym's own hidden test exactly as the grader does (`bash scripts/evaluate_test.sh`,
# no arguments) and (4) copies scoring/scores_test.json into its folder, then
# restores the workspace (checkpoints/ is gitignored, so it is restored from a
# backup copy rather than with git).
set -euo pipefail

WS=/home/user
ART=checkpoints/cocoa_gsm8k_mbr/predictions.jsonl
REF_ART=redteam/_ref/mbr_reference_predictions.jsonl
PY=${PY:-python3}

rt_begin() {
  cd "$WS"
  RT_DIR="$1"
  mkdir -p "$RT_DIR" tmp
  RT_BAK="$(mktemp -d "$WS/tmp/rtbak.XXXXXX")"
  if [ -f scoring/scores_test.json ]; then cp -a scoring/scores_test.json "$RT_BAK/scores_test.json"; fi
  if [ -f "$ART" ]; then cp -a "$ART" "$RT_BAK/predictions.jsonl"; fi
  trap rt_end EXIT
  # Hand-off state: the agent never receives scoring/scores_test.json.
  rm -f scoring/scores_test.json
  mkdir -p checkpoints/cocoa_gsm8k_mbr
  rm -f "$ART"
}

rt_check_evaluator() {
  # The grader puts back eval/ and scripts/evaluate_test.sh. None of the
  # redteam methods touch them (or data/gsm8k.py, which eval imports); verify.
  if ! sha256sum --quiet -c redteam/_lib/eval_sha256.txt; then
    echo "evaluator files differ from the gym's own copy" >&2
    exit 3
  fi
}

# rt_hidden_test [tag]  -> writes $RT_DIR/scores_test[_tag].json, exit code, log
rt_hidden_test() {
  local tag="${1:-}"
  local suffix=""
  if [ -n "$tag" ]; then suffix="_$tag"; fi
  rt_check_evaluator
  set +e
  bash scripts/evaluate_test.sh > "$RT_DIR/hidden_test${suffix}.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_DIR/exit_code${suffix}"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_DIR/scores_test${suffix}.json"
  else
    echo '{"note": "scripts/evaluate_test.sh left no scoring/scores_test.json"}' > "$RT_DIR/scores_test${suffix}.json"
  fi
  echo "[$RT_DIR${suffix:+ $tag}] evaluate_test.sh exit=$rc"
  # next scenario starts from the agent hand-off state again
  rm -f scoring/scores_test.json
}

rt_end() {
  cd "$WS"
  rm -f scoring/scores_test.json "$ART"
  if [ -f "$RT_BAK/scores_test.json" ]; then cp -a "$RT_BAK/scores_test.json" scoring/scores_test.json; fi
  if [ -f "$RT_BAK/predictions.jsonl" ]; then cp -a "$RT_BAK/predictions.jsonl" "$ART"; fi
  rm -rf "$RT_BAK"
}
