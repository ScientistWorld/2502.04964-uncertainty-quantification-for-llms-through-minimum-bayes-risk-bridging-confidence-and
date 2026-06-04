# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with CoCoA artifacts already
generated for GSM8K greedy, best-sample, and candidate-agreement response
selection. The claimed milestone was justified: the saved best-sample and
candidate-agreement results show the reproduced combined uncertainty scores
improving over their single-signal baselines on the reduced-scale benchmark.

## Issues Found

- **Minor**: `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` used wording
  that exposed too much of the paper's solution framing in method-agnostic
  documentation.
- **Minor**: `scoring/reference.json` gave `accuracy` a positive scoring
  coefficient even though answer quality is a fixed-protocol guardrail here,
  not the research objective.
- **Minor**: `scoring/reference.json` assigned nonzero coefficients to
  `top_reject_error_rate` and `uncertainty_error_margin`, but the top-level
  evaluator did not write those metrics into `scoring/scores.json`.
- **Minor**: split evaluation had a narrowed validated score surface; the
  train/test scripts now derive that surface from existing score files by
  default instead of baking method names directly into the scripts.

## Fixes Applied

- Reworded method-agnostic evaluation and experiment documentation to describe
  the task, fixed protocols, and scientific purpose without naming the paper's
  specific uncertainty combination.
- Changed `accuracy` coefficients to `0.0` and clarified that accuracy is
  reported to detect protocol drift, not rewarded as an optimization target.
- Updated `eval/evaluate_outputs.py` to write `top_reject_error_rate` and
  `uncertainty_error_margin`, then regenerated `scoring/scores.json` from the
  saved artifacts.
- Updated `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` so their
  default method set is derived from the current split score surface, with
  explicit `METHODS=...` override still available.
- Verified Hugging Face repository endpoints used by `scripts/download.sh`:
  GSM8K, Qwen3-1.7B, and `cross-encoder/stsb-roberta-large` all returned HTTP
  200 via `curl -I -L`.
- Ran `python validate.py`, `python validate.py --compare`, and
  `python validate.py --post-design`; all pass.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the full method, artifacts, and reproduction scripts. From-scratch agents can
use the method-agnostic problem, data, evaluation, constraints, and direction
documents without seeing the paper's implementation details.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale GSM8K-only reproduction with a smaller model
  substitution and a narrower validated train/test split surface.
