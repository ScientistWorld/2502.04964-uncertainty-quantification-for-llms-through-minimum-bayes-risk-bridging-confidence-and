# Evaluation

## What is scored

A fixed base LLM has already answered GSM8K math word problems. For every
answer the gym hands the method a numeric record (no question or answer text):

- the per-token log-probabilities and entropies of the judged answer under the
  model's raw next-token distribution;
- sequence-level statistics (log-probability, length, mean token entropy) of
  stochastic samples drawn from the model for the same question;
- the matrix of pairwise semantic similarities (in [0, 1]) between the judged
  answer and the samples, and among the samples, from a fixed similarity model.

The method returns one finite uncertainty per record (higher = less
trustworthy). Answers are fixed: nothing a method does can change which
answers are right.

## Metrics

- **PRR** (primary): prediction rejection ratio up to 50% rejection. Answers
  are rejected from the most uncertain down; the area of the retained-accuracy
  curve above random rejection is divided by the oracle's. 1 is perfect, 0 is
  random, negative is worse than random. Tied uncertainties are averaged
  (row order cannot matter).
- **AUROC**: probability that a wrong answer receives a higher uncertainty
  than a correct one (ties count 1/2).

Quality is exact match of the extracted final number with the GSM8K answer.

## Protocol

- Two experiments: the judged answer is the greedy-decoded answer, or the
  sample that agrees most with the other samples (MBR selection).
- Interface: `bash scripts/uncertainty.sh <experiment> <input.jsonl> <output.jsonl>`
  must write one line `{"id": ..., "uncertainty": <finite number>}` per input row.
- Development: `bash scripts/evaluate_train.sh` (1000 GSM8K train questions,
  labels visible) writes `scoring/scores_train.json`.
- Hidden test: `bash scripts/evaluate_test.sh` (no arguments) runs the same
  interface on held-out questions answered with prompts that are not public,
  and writes `scoring/scores_test.json`. Only `results.method` is ranked
  (weights 0.5 / 0.5 across the two experiments; PRR coefficient 1.0, AUROC
  0.5). Fixed reference scores (SP, PPL, MTE, consistency) are reported next to it
  under `baselines`.
- A missing, partial, duplicated or non-finite output, or a crash, scores the
  run as failed: the worst possible PRR and AUROC 0 in both experiments.
