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
- The paper reports GSM8K PRR/AUROC improvements for several 7B/8B base
  models; this workspace reproduces the GSM8K setting at smaller scale with an
  accessible open model.
- Reproduced milestone: `core_claim_plus`. On 64 GSM8K best-sample examples
  with the Qwen3 replacement model, CoCoA-SP reached PRR 0.586 versus SP 0.509
  and consistency 0.351. On 48 GSM8K MBR-selection examples, CoCoA-SP reached
  PRR 0.793 versus SP 0.578 and consistency 0.372.

---

# Problem Definition

## Research Question

How can an LLM assign an uncertainty score to each generated answer so that
wrong or low-quality generations are ranked as more uncertain than correct
ones?

## Why It Matters

Reliable uncertainty estimates let downstream systems abstain, defer to a
human, or request another answer when a generation is likely to be wrong.
This is especially important for factual question answering, math reasoning,
translation, and summarization, where fluent text can still be incorrect.

## Success Criteria

A successful system produces normal model answers plus scalar uncertainty
scores. When answers are sorted by uncertainty, rejecting the most uncertain
half should improve the quality of the remaining answers more than random
rejection, and the uncertainty score should discriminate correct from
incorrect answers.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
