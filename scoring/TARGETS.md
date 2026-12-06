# Evaluation Targets

## Primary: gsm8k_greedy_uncertainty

Rank fixed greedy-decoded GSM8K answers so that wrong answers come first.
- **Metric**: `prr` (higher is better, coefficient 1.0), plus `auroc`
  (higher is better, coefficient 0.5).
- **Weight**: 0.5.
- **Run**: `bash scripts/evaluate_test.sh` (hidden test, writes
  `scoring/scores_test.json`); development: `bash scripts/evaluate_train.sh`.
- **Comparison**: the fixed single-signal references reported under
  `baselines` (SP, PPL, MTE, consistency); the paper's claim is that combining
  confidence and consistency beats each of them.

## Primary: gsm8k_mbr_uncertainty

Same ranking task when the judged answer is the MBR-selected sample.
- **Metric**: `prr` (coefficient 1.0) and `auroc` (coefficient 0.5).
- **Weight**: 0.5.
- **Run**: as above (both experiments are scored by one run).

## Constraint: fixed answers and valid output

The generated answers, samples and similarities are fixed by the gym, so a
method cannot gain by changing answers or the task. A run whose output does not
contain exactly one finite uncertainty per row is scored as failed (worst PRR
and AUROC 0 in every experiment); this is enforced by the evaluator, not a
separate metric.
