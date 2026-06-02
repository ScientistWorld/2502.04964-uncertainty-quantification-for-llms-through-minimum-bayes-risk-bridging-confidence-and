# Evaluation

## Metrics

The primary metric is Prediction Rejection Ratio (PRR), computed up to a
50% rejection threshold. Predictions are sorted by their submitted uncertainty
score, the most uncertain examples are progressively rejected, and the mean
quality of the retained predictions is integrated over rejection rates. PRR is
the area improvement over random rejection divided by the improvement achieved
by an oracle ranking. Higher is better.

For question answering, answer quality is exact-match accuracy after extracting
the final numeric answer. AUROC is also reported for whether the uncertainty
score identifies incorrect answers; higher is better.

## Baselines and Targets

The benchmark reports information-only uncertainty scores, consistency-only
uncertainty, and combined uncertainty scores. A useful solution should improve
PRR over the single-signal baselines without reducing answer accuracy through a
different generation protocol.

## Evaluation Protocol

The current reusable benchmark evaluates GSM8K test questions under greedy,
best-sample, and MBR response-selection protocols. A method writes JSONL
records containing a generated answer, a gold answer, and named uncertainty
scores. `scripts/evaluate.sh` recomputes exact-match quality from the artifact
and writes `scoring/scores.json`; it does not call the method implementation.
