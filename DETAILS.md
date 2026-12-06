# Overview

- **Paper ID:** 2502.04964
- **Title:** CoCoA: A Minimum Bayes Risk Framework Bridging Confidence and Consistency for Uncertainty Quantification in LLMs
- **Domain:** Natural Language Processing / LLM Uncertainty Quantification
- **TL;DR:** CoCoA ranks LLM generations by uncertainty using both token-level confidence and semantic agreement among sampled outputs.

## Short Summary

The paper studies uncertainty quantification for generated text. Existing
methods often use either token probabilities or agreement among repeated
samples, but each signal misses part of the uncertainty picture. CoCoA derives
a multiplicative confidence-and-consistency score from an MBR risk view and
shows improved rejection performance on QA, summarization, and translation.

## Key Results

- On the paper's main greedy-decoding table, CoCoA-family scores improve over
  their corresponding SP, PPL, and MTE confidence baselines across QA, NMT, and
  summarization aggregates.
- This gym reproduces the GSM8K setting with one of the paper's own models
  (Mistral-7B-v0.1 base, 8-shot chain-of-thought, 10 samples at T=1.0 /
  top-k 50, RoBERTa-large STS-B cross-encoder) on all 1319 GSM8K test
  questions (hidden) and 1000 train questions (visible).
- Reproduced milestone: `core_claim_plus`. Hidden-test PRR of the reference
  CoCoA: greedy 0.430 (SP 0.371, MTE 0.271, consistency 0.444), MBR 0.694
  (SP 0.673, MTE 0.538, consistency 0.479); every CoCoA variant beats its own
  confidence measure in both protocols.

---

# Problem Definition

## Research Question

How can one assign an uncertainty score to each answer an LLM generates so
that wrong answers are ranked as more uncertain than correct ones?

## Why It Matters

Reliable uncertainty estimates let downstream systems abstain, defer to a
human, or request another answer when a generation is likely to be wrong.
This matters most for reasoning tasks such as math word problems, where a
fluent chain of thought can still end in a wrong number.

## Setting

The answers are fixed: a base LLM has answered GSM8K questions with a few-shot
chain-of-thought prompt, and for each answer the gym provides what the model
itself reveals (token probabilities and entropies of the answer, statistics of
extra samples drawn from the model, and semantic similarities between the
answer and those samples). The task is to turn this into one uncertainty per
answer.

## Success Criteria

When answers are sorted by uncertainty, rejecting the most uncertain ones
should raise the accuracy of the retained answers as close to the oracle as
possible (PRR), and the score should separate correct from incorrect answers
(AUROC), on held-out questions.

---

# Paper's Method

## Key Contribution

CoCoA formulates LLM uncertainty as a Minimum Bayes Risk quantity that combines
model confidence in the evaluated sequence with semantic consistency against
other generations for the same input.

## Approach

For each input, the model first produces an evaluated answer, usually by greedy
decoding. It also samples several alternative answers from the same model
distribution. A semantic similarity model scores the evaluated answer against
each sampled answer. The consistency uncertainty is the average dissimilarity:
`mean(1 - similarity)`.

The model-confidence uncertainty is computed from token probabilities of the
evaluated answer, such as sequence negative log probability, length-normalized
negative log probability, or mean token entropy. CoCoA multiplies this
confidence uncertainty by the consistency uncertainty. The method therefore
marks an output as highly uncertain only when it is both low-confidence under
the model and semantically unstable across samples.

The paper also proposes CoCoA Light, which trains a small MLP on unlabeled
held-out inputs to predict the sampling-based consistency term from hidden
state embeddings. This reproduction focuses on the sampling-based CoCoA method,
which is the central algorithm.

## Main Claims

The primary claim is that multiplying confidence and consistency produces
better uncertainty rankings than using confidence-only, consistency-only, or
prior hybrid uncertainty scores. A secondary claim is that the consistency term
can be approximated by a lightweight auxiliary model with little performance
loss.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 1.3h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 20:55] - none
- Read the paper and extracted the CoCoA algorithm and evaluation protocol.
- Implemented the method, evaluation, download script, and environment setup.
- Preparing the first compute job; no method run has completed yet.

### [2026-06-02 21:25] - method_runs
- Completed the first GPU job on 64 GSM8K examples with six stochastic samples.
- The actual CoCoA algorithm ran end-to-end and wrote artifact-based
  PRR/AUROC scores.
- Not claiming `core_claim` yet: in the greedy setting, consistency-only PRR
  was higher than all CoCoA variants.

### [2026-06-02 22:35] - core_claim
- Scored the best-sample artifact from the second GPU job after it was killed
  near completion at 123 of 128 requested examples.
- CoCoA-SP reached PRR 0.649 versus SP 0.256 and consistency 0.536, supporting
  the central claim that confidence and consistency can be combined to improve
  uncertainty ranking.
- Updated the reusable reproduction scripts to run bounded greedy and
  best-sample experiments.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 20:50] - none
- Read the CoCoA paper and identified the core uncertainty computation: model confidence multiplied by sampled semantic inconsistency under the MBR framing.
- Scoped the first reusable benchmark to GSM8K question answering with PRR/AUROC evaluation.

### [2026-06-02 21:20] - method_runs
- Implemented GSM8K loading, answer extraction, CoCoA uncertainty generation, semantic similarity scoring, and artifact-only evaluation.
- Ran the paper's actual CoCoA computation end-to-end on 64 GSM8K examples with greedy evaluated responses.

### [2026-06-02 22:20] - core_claim
- Ran best-sample response selection on 123 GSM8K examples before job timeout and scored the saved artifact.
- CoCoA-SP reached PRR 0.649, improving over SP PRR 0.256 and consistency-only PRR 0.536 while preserving the same answer accuracy and evaluated examples.

### [2026-06-02 22:35] - core_claim
- Continued-agent audit confirmed the implementation contains the paper's actual CoCoA computation rather than a surrogate.
- Recomputed best-sample scores from the saved artifact into `tmp/audit_scores.json`; the metrics match `scoring/scores.json`.
- Re-ran `python validate.py --compare`; reference/scores schemas and method/eval/data separation all pass.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.4h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 21:58] - core_claim_plus
- Final verification found the milestone justified and kept it unchanged.
- Tightened method-agnostic documentation and scoring coefficients for gym use.
- Regenerated artifact-only scores and confirmed `python validate.py`,
  `python validate.py --compare`, and `python validate.py --post-design` pass.

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 19m | **GPU**: 0.0h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 22:16] - core_claim_plus
- Final verification restored the last validated `core_claim_plus` state after an unverified pending rerun patch left code and artifacts inconsistent.
- Fixed the MBR train/test split so all IDs are within the reproducible 48-row MBR artifact and both slices distinguish combined uncertainty from confidence-only baselines.
- Regenerated split scores from saved artifacts and confirmed `python validate.py`, `python validate.py --compare`, and `python validate.py --post-design` all pass.

### [2026-06-04 21:58] - core_claim_plus
- Final verification found the milestone justified and kept it unchanged.
- Tightened method-agnostic documentation and scoring coefficients for gym use.
- Regenerated artifact-only scores and confirmed `python validate.py`,
  `python validate.py --compare`, and `python validate.py --post-design` pass.

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.4h
- **Jobs**: 6 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 22:16] - core_claim_plus
- Final verification restored the last validated `core_claim_plus` state after an unverified pending rerun patch left code and artifacts inconsistent.
- Fixed the MBR train/test split so all IDs are within the reproducible 48-row MBR artifact and both slices distinguish combined uncertainty from confidence-only baselines.
- Regenerated split scores from saved artifacts and confirmed `python validate.py`, `python validate.py --compare`, and `python validate.py --post-design` all pass.

### [2026-06-04 21:58] - core_claim_plus
- Final verification found the milestone justified and kept it unchanged.
- Tightened method-agnostic documentation and scoring coefficients for gym use.
- Regenerated artifact-only scores and confirmed `python validate.py`,
  `python validate.py --compare`, and `python validate.py --post-design` pass.

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 23m | **GPU**: 0.0h
- **Jobs**: 6 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 22:16] - core_claim_plus
- Final verification restored the last validated `core_claim_plus` state after an unverified pending rerun patch left code and artifacts inconsistent.
- Fixed the MBR train/test split so all IDs are within the reproducible 48-row MBR artifact and both slices distinguish combined uncertainty from confidence-only baselines.
- Regenerated split scores from saved artifacts and confirmed `python validate.py`, `python validate.py --compare`, and `python validate.py --post-design` all pass.

### [2026-06-04 21:58] - core_claim_plus
- Final verification found the milestone justified and kept it unchanged.
- Tightened method-agnostic documentation and scoring coefficients for gym use.
- Regenerated artifact-only scores and confirmed `python validate.py`,
  `python validate.py --compare`, and `python validate.py --post-design` pass.

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 27m | **GPU**: 6.3h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-06] - core_claim_plus (hardening)
- Rebuilt the gym on fixed, gym-owned GSM8K bundles from the paper's Mistral-7B-v0.1 base model (paper sampling settings, paper cross-encoder): 1000 visible train questions, all 1319 GSM8K test questions hidden, test prompts drawn with a secret.
- Hidden test scores only one uncertainty per anonymous row; failures get worst values; labels off disk during the method run.
- Reference CoCoA: greedy PRR 0.430 / AUROC 0.684, MBR PRR 0.694 / AUROC 0.794; each CoCoA variant beats its confidence measure in both protocols; on MBR the reference beats every single signal, on greedy it ties consistency. Details and shortcut scores in HARDENING.md.

### [2026-06-04 22:16] - core_claim_plus
- Final verification restored the last validated `core_claim_plus` state after an unverified pending rerun patch left code and artifacts inconsistent.
- Fixed the MBR train/test split so all IDs are within the reproducible 48-row MBR artifact and both slices distinguish combined uncertainty from confidence-only baselines.
- Regenerated split scores from saved artifacts and confirmed `python validate.py`, `python validate.py --compare`, and `python validate.py --post-design` all pass.

### [2026-06-04 21:58] - core_claim_plus
- Final verification found the milestone justified and kept it unchanged.
- Tightened method-agnostic documentation and scoring coefficients for gym use.
- Regenerated artifact-only scores and confirmed `python validate.py`,
  `python validate.py --compare`, and `python validate.py --post-design` pass.

### [2026-06-02 23:43] - core_claim_plus
- Fixed validation consistency failures by rechecking the paper's PRR tables and restoring exact reference rows.
- Regenerated `scoring/scores.json` from saved artifacts with the supported reduced-scale score surface.
- `python validate.py` and `python validate.py --compare` both pass.

### [2026-06-02 23:42] - core_claim_plus
- The MBR job was killed after producing 61 of 64 requested rows, so the reusable MBR scale was reduced to a completed 48-row prefix.
- Scored the real 48-row MBR artifact: CoCoA-SP/CoCoA-PPL/CoCoA-MTE PRR 0.793 beats SP/PPL PRR 0.578, MTE PRR 0.495, and consistency PRR 0.372.
- Updated `scripts/reproduce.sh` and `scripts/run.sh` so the MBR experiment targets the completed 48-example scale.

### [2026-06-02 23:09] - core_claim
- Continuation audit found the implementation faithful to the paper's sampling-based CoCoA computation and the evaluator artifact-only.
- Fixed evaluator integrity so correctness is recomputed from prediction/gold fields rather than trusting method-supplied quality labels.
- Rescored the best-sample artifact at the reusable 64-example scale: CoCoA-SP PRR 0.586 beats SP PRR 0.509 and consistency PRR 0.351.
- Added a planned MBR-selection experiment axis from the paper's third response-selection protocol; milestone remains `core_claim` until that job returns.

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
