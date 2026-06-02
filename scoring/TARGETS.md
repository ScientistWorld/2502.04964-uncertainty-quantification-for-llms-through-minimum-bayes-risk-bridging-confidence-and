# Evaluation Targets

## Primary: gsm8k_greedy_uncertainty

Tests whether uncertainty scores rank incorrect GSM8K greedy generations above
correct ones.
- **Metric**: `prr` (higher is better)

## Primary: gsm8k_best_sample_uncertainty

Tests the same uncertainty ranking task when the evaluated answer is selected
as the most probable stochastic sample, matching a second response-selection
protocol from the paper.
- **Metric**: `prr` (higher is better)

## Primary: gsm8k_mbr_uncertainty

Tests the same uncertainty ranking task when the evaluated answer is selected
by minimum Bayes risk consistency among sampled candidates, matching the
paper's third response-selection protocol.
- **Metric**: `prr` (higher is better)

## Constraint: answer_quality

Checks that uncertainty ranking is evaluated on actual generated answers rather
than on a changed task or empty output format.
- **Metric**: `accuracy` (higher is better)

## Constraint: evaluated_scale

Tracks how many test examples were evaluated so improvements cannot come from
silently scoring only a tiny favorable subset.
- **Metric**: `num_examples` (higher is better as a coverage indicator)
