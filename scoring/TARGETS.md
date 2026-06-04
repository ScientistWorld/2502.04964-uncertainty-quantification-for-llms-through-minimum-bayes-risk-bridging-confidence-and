# Evaluation Targets

## Primary: gsm8k_greedy_uncertainty

Tests whether uncertainty scores rank incorrect GSM8K greedy generations above
correct ones.
- **Metric**: `prr` (higher is better)
- **Run**: `bash scripts/evaluate.sh checkpoints/cocoa_gsm8k/predictions.jsonl gsm8k_greedy_uncertainty`
- **Constraint target**: `accuracy` and `num_examples` verify that the same
  generated answers and the intended evaluation scale are being scored.
- **Ablation target**: compare the combined uncertainty scores against their
  single-signal counterparts in `scores.json`, including confidence-only,
  consistency-only, and DegMat-style graph baselines; the combined scores
  should not win by changing the answer-generation task.

## Primary: gsm8k_best_sample_uncertainty

Tests the same uncertainty ranking task when the evaluated answer is selected
as the most probable stochastic sample, matching a second response-selection
protocol from the paper.
- **Metric**: `prr` (higher is better)
- **Run**: `bash scripts/evaluate.sh checkpoints/cocoa_gsm8k_best_sample/predictions.jsonl gsm8k_best_sample_uncertainty`
- **Constraint target**: `accuracy` and `num_examples` verify that the fixed
  best-sample answer selection and scale are preserved.
- **Ablation target**: compare combined uncertainty scores against the
  corresponding confidence-only, agreement-only, and DegMat scores listed for
  this experiment in `scores.json`.

## Primary: gsm8k_mbr_uncertainty

Tests the same uncertainty ranking task when the evaluated answer is selected
by minimum Bayes risk consistency among sampled candidates, matching the
paper's third response-selection protocol.
- **Metric**: `prr` (higher is better)
- **Run**: `bash scripts/evaluate.sh checkpoints/cocoa_gsm8k_mbr/predictions.jsonl gsm8k_mbr_uncertainty`
- **Constraint target**: `accuracy` and `num_examples` verify that the fixed
  MBR-style answer selection and bounded 48-example scale are preserved.
- **Ablation target**: compare combined uncertainty scores against the
  corresponding single-signal uncertainty scores, including DegMat; this is the
  split surface also used by `scripts/evaluate_train.sh` and
  `scripts/evaluate_test.sh`.

## Constraint: answer_quality

Checks that uncertainty ranking is evaluated on actual generated answers rather
than on a changed task or empty output format.
- **Metric**: `accuracy` (higher is better)
- **Applies to**: all experiments in `scores.json`.

## Constraint: evaluated_scale

Tracks how many test examples were evaluated so improvements cannot come from
silently scoring only a tiny favorable subset.
- **Metric**: `num_examples` (higher is better as a coverage indicator)
- **Applies to**: all experiments in `scores.json`.
