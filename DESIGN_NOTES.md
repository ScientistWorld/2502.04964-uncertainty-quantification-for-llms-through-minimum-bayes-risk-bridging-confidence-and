# Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. They now call separate train/test modules and write only `scoring/scores_train.json` and `scoring/scores_test.json`.
- Read `eval/train/evaluate.py` and `eval/test/evaluate.py`. Both evaluators score method-produced prediction artifacts and do not rerun the method inline.
- Checked for train/test cross-imports and paper-agreement metric names. No cross-imports or paper-fit scoring metrics were found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran static checks only: `bash -n` on both split scripts, JSON validation for `scoring/reference.json`, and Python compilation for the edited evaluators.

## Changed

- Added two uncertainty-ranking triangulation metrics to both slices:
  - `top_reject_error_rate`, which checks whether the highest-uncertainty quarter actually concentrates incorrect answers.
  - `uncertainty_error_margin`, which checks the standardized uncertainty gap between incorrect and correct answers.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`, including the new anti-shortcut metrics.
- Changed both split wrappers to evaluate all three reference experiments by default instead of silently scoring only `gsm8k_greedy_uncertainty`.
- Removed the test evaluator's dependency on `scoring/scores_train.json`; held-out testing can now run directly against a final method artifact without needing visible train scores first.

## Runtime concerns for next iteration

- The even/odd artifact-row split is lightweight and method-sensitive, but the available artifacts are small. The runner should inspect whether train/test metrics are noisy or saturated, especially for `top_reject_error_rate`.
- The default wrappers assume the three existing artifact paths under `checkpoints/`. If a future method writes a different set of final artifacts, callers should pass artifact paths explicitly or update the method-side output contract.
- The hidden test slice still uses the same task and generated artifacts as train. It should catch row-index and metric-surface overfitting, but it is not a stronger OOD split.
