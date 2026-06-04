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

## Evaluation Protocol

The current reusable benchmark evaluates GSM8K test questions under fixed
response-selection protocols: greedy decoding, most-probable sampled response,
and agreement-selected sampled response. A method writes JSONL records
containing a generated answer, a gold answer, and named uncertainty scores.
`scripts/evaluate.sh` recomputes exact-match quality from the artifact and
writes `scoring/scores.json`; it does not call the method implementation.

Future methods should improve uncertainty ranking for the same generated-answer
task. They should not improve scores by changing prompts, filtering examples,
using a larger generator, or otherwise changing the answer-generation protocol.
