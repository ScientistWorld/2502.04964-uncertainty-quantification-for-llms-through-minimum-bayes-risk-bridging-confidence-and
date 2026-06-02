# Progress

## What Works

- Read the paper and identified the core CoCoA algorithm: confidence
  uncertainty multiplied by sampled semantic consistency uncertainty.
- Implemented GSM8K data loading, numeric answer extraction, CoCoA uncertainty
  generation, baseline artifact generation, and artifact-only evaluation that
  recomputes correctness from each artifact's prediction and gold answer.
- Cached GSM8K, Qwen3-1.7B, and the RoBERTa-large STS cross-encoder before
  compute submission.
- Continuation audit verified that `method/` implements the CoCoA computation
  directly, `eval/` only reads saved artifacts, and `data/`/`eval/` do not
  import from `method/`.

## Results

- Completed the first GPU job on 64 GSM8K test examples with six stochastic
  samples per input and cross-encoder similarity. The run produced
  `checkpoints/cocoa_gsm8k/predictions.jsonl` and `scoring/scores.json`.
- Greedy-selection reproduced scores (`scoring/scores.json`, using the
  documented Qwen3-1.7B model substitution):
  - SP PRR 0.203, AUROC 0.561
  - PPL PRR 0.181, AUROC 0.548
  - MTE PRR 0.116, AUROC 0.535
  - Consistency PRR 0.545, AUROC 0.760
  - CoCoA-SP PRR 0.391, AUROC 0.697
  - CoCoA-PPL PRR 0.391, AUROC 0.694
  - CoCoA-MTE PRR 0.421, AUROC 0.689
- This reaches `method_runs`: the paper's CoCoA computation executed
  end-to-end and was evaluated from saved artifacts. It does not yet reach
  `core_claim`, because consistency-only was stronger than the CoCoA variants
  in this first greedy setting.
- The second GPU job was killed after writing 123 of 128 requested best-sample
  examples, before its final evaluation step. A continuation audit rescored the
  first 64 examples so the committed scores match the bounded scale used by
  `scripts/reproduce.sh`.
- Best-sample reproduced scores on 64 examples (`scoring/scores.json`, using
  the documented Qwen3-1.7B model substitution):
  - SP PRR 0.509, AUROC 0.720
  - PPL PRR 0.350, AUROC 0.641
  - MTE PRR 0.215, AUROC 0.573
  - Consistency PRR 0.351, AUROC 0.681
  - CoCoA-SP PRR 0.586, AUROC 0.767
  - CoCoA-PPL PRR 0.378, AUROC 0.702
  - CoCoA-MTE PRR 0.448, AUROC 0.692
- This reaches `core_claim`: in the best-sample setting, Qwen3 CoCoA-SP
  improves over both its confidence-only component and the consistency-only
  constraint.
- A continuation audit fixed an evaluation integrity issue: `eval/` no longer
  trusts method-supplied quality labels and instead derives correctness from
  `prediction` and `gold` fields in the artifact.

## Remaining

- The next submitted job targets MBR response selection on GSM8K, matching the
  paper's third response-selection protocol.
- Higher milestones beyond that would require more QA datasets,
  NMT/summarization tasks, or a closer 7B/8B base model match.
- The reusable `scripts/reproduce.sh` uses bounded 64-example runs for greedy
  and best-sample settings so it can complete reliably inside the environment.

## Issues

- Full paper scale is infeasible in the 10 GPU-hour budget: the paper reports
  roughly 400 GPU-days for the complete study.
- No audit blockers remain. `python validate.py --compare` passes.

## Deviations from Paper

- The paper evaluates LLaMA 3.1 8B Base, Mistral 7B Base, Falcon 3 7B Base, and
  Gemma 3 12B Base. This reproduction uses Qwen3-1.7B because the 7B/8B models
  were not available in shared storage and full-scale downloads/runs are too
  costly for the budget. The CoCoA algorithm is unchanged.
- The paper reports broad QA/NMT/SUM evaluation. This reproduction starts with
  GSM8K QA only, using the same style of greedy evaluated answer, stochastic
  samples, token-probability confidence, semantic similarity, PRR, and AUROC.
- The method uses six stochastic samples and 64 examples for the greedy job,
  rather than the paper's full sample/test scale, to establish the pipeline
  within budget.
- The best-sample protocol uses eight stochastic samples and is scored on 64
  examples. The existing local artifact contains additional examples from a
  partially killed 128-example job, but the committed score and reusable script
  are intentionally bounded to 64.
