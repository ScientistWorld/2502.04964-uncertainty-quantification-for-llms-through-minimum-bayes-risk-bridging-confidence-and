# Progress

## What Works

- Read the paper and identified the core CoCoA algorithm: confidence
  uncertainty multiplied by sampled semantic consistency uncertainty.
- Implemented GSM8K data loading, numeric answer extraction, CoCoA uncertainty
  generation, baseline artifact generation, and artifact-only evaluation.
- Cached GSM8K, Qwen3-1.7B, and the RoBERTa-large STS cross-encoder before
  compute submission.

## Results

No compute result has returned yet. The next submitted job runs the method on
64 GSM8K test examples with six stochastic samples per input and writes
`scoring/scores.json`.

## Remaining

- Run the compute job and inspect PRR/AUROC for SP, PPL, MTE, Consistency, and
  CoCoA variants.
- If the result does not support the core claim, increase examples/samples or
  adjust the prompt while preserving the paper's method.

## Issues

- Full paper scale is infeasible in the 30 GPU-hour budget: the paper reports
  roughly 400 GPU-days for the complete study.

## Deviations from Paper

- The paper evaluates LLaMA 3.1 8B Base, Mistral 7B Base, Falcon 3 7B Base, and
  Gemma 3 12B Base. This reproduction uses Qwen3-1.7B because the 7B/8B models
  were not available in shared storage and full-scale downloads/runs are too
  costly for the budget. The CoCoA algorithm is unchanged.
- The paper reports broad QA/NMT/SUM evaluation. This reproduction starts with
  GSM8K QA only, using the same style of greedy evaluated answer, stochastic
  samples, token-probability confidence, semantic similarity, PRR, and AUROC.
- The method uses six stochastic samples and 64 examples for the first job,
  rather than the paper's full sample/test scale, to establish the core claim
  within budget.
