# HARDENING (iteration 11): CoCoA on GSM8K

## Summary

**Better results now score higher.** The old test was 24 rows of an artifact the method wrote itself. Most of the red team's shortcuts reached the PRR ceiling there.

The gym now owns the inputs. It builds fixed bundles: answers, samples, token statistics and similarities from the paper's own generator. The method returns one number per anonymous row, and nothing else is read.

The hidden test covers all 1319 GSM8K test questions. Their prompts are drawn with a secret, so the hidden answers cannot be regenerated from public code.

| | Before (REDTEAM, old gym) | After (this iteration) |
|---|---|---|
| Hidden test size | 24 rows (4 correct), MBR only | 1319 + 1319 rows (greedy and MBR), about 40% / 33% correct |
| What the method controls | the whole artifact: answers, gold, ids, uncertainties | one finite uncertainty per fixed row id |
| Generator | Qwen3-1.7B (post-trained), zero-shot, 96 tokens (truncated) | **Mistral-7B-v0.1 base (paper model)**, 8-shot CoT, 256 tokens, stop at blank line |
| Reference (CoCoA) | MBR PRR 0.695, AUROC 0.663 | greedy PRR **0.430**, AUROC **0.684**; MBR PRR **0.694**, AUROC **0.794** |
| Noise | PRR seed sd ≈ 0.27 | sampling noise 0 (fixed bundle); bootstrap sd over questions 0.037 / 0.033 |
| Best honest variant vs reference | not separable (4× samples did not move the score) | +0.156 raw; ΔPRR +0.159 [+0.096, +0.226] greedy, +0.080 [+0.031, +0.128] MBR |

All numbers come from `redteam/hardening/results/` (final build) and `redteam/hardening/results_v1_public_prompt/` (first build, public prompt):
- every variant and shortcut was run through the real `bash scripts/evaluate_test.sh` by `run_suite.py`;
- bootstrap intervals come from `analyze.py` (1000 paired resamples of questions);
- "raw" means Σ_exp 0.5 · (ΔPRR + 0.5 · ΔAUROC) versus the reference, i.e. the `reference.json` weights and coefficients without the cross-attempt normalisation.

## What changed

1. **Fixed, gym-owned inputs** (`data/gsm8k_uq.py`, `data/build_train_bundle.py`, `eval/test/build_test_bundle.py`).
   - **Generator.** Mistral-7B-v0.1 base, one of the paper's three models, replacing the Qwen3 substitute.
   - **Sampling.** The paper's settings: T = 1.0, top-k 50, top-p 1.0, with 10 samples per question.
   - **Similarity.** The paper's RoBERTa-large STS-B cross-encoder.
   - **Prompt.** 8-shot chain-of-thought, up to 256 new tokens, stopping at a blank line. This removes the old truncation regime: 46–48 of 48 answers had been cut at 96 tokens.
   - **Token statistics.** Token log-probs and entropies come from the *raw* model distribution, not the top-k-processed scores.
   - **Consistency term.** It no longer includes the judged answer compared with itself.
   - **Bundles.** Text-free: per-token log-probs and entropies of the judged answer, sample statistics, and the full similarity matrix. Row ids are random and row order is shuffled.
   - **Splits.** Train is 1000 GSM8K train questions (visible, with labels). The hidden test is the 1319 GSM8K test questions; its labels are in `eval/test/private/`.
2. **Secret per-question prompts.** Every question gets its own 8 exemplars, taken from GSM8K train solutions (excluding train-bundle questions).
   - Train draws use a public key.
   - Test draws use a key derived from `eval/test/private/secret.txt`.
   - The same pool and format are used for both, so train and test are comparable: accuracy is 0.398 vs 0.397 on greedy, 0.329 vs 0.334 on MBR.
3. **Hidden evaluator** (`eval/test/evaluate.py`).
   - It is self-contained, imports only the standard library, and runs as `python -I`, so files planted in the workspace cannot be imported into it.
   - It deletes any old `scoring/scores_test.json` first.
   - It loads labels into memory and removes `eval/test/private/` from disk while the method runs.
   - It runs the method in its own session and kills that session when the method returns.
   - It validates the output: exactly one finite number per known id. Anything else marks the run failed, and so does any crash. A failed run gets the worst value in both metrics of both experiments: anti-oracle PRR and AUROC 0.
   - Only `results.method` is ranked. The fixed baselines (SP, PPL, MTE, consistency) are reported under `baselines`, outside `results`.
4. **Metrics.**
   - Scored: PRR at 50% rejection (coefficient 1.0) and AUROC (0.5), as in the paper. Ties are averaged, so row order cannot matter.
   - Dropped: `top_reject_error_rate` (saturated at 1.0 for every method), `uncertainty_error_margin` (its bound moves with accuracy), and accuracy/`num_examples` as metrics. Answers are fixed, so accuracy cannot be gamed; it is still reported per experiment.
   - Dropped the best-sample experiment. The old hidden test never scored it, and in the paper the most-probable-sample protocol is saturated on GSM8K: PPL PRR 0.93–1.00.
5. **Weights.** Greedy 0.5 and MBR 0.5.
   - The paper presents the response-selection protocols as parallel setups, and the earlier gym weighted them equally (0.34/0.33/0.33).
   - My first pass used 0.6/0.4 without a paper-based reason. That choice matters for one honest baseline (MCSE, see below), so it is reported here.
6. **`reference.json`.** It now holds the paper's Mistral-7B GSM8K rows: PRR from Tables 11/13, AUROC from Table 16. The `method` slot carries the CoCoA variant the reference selects on train (CoCoA_MTE for greedy, CoCoA_SP for MBR).
7. **Scripts.**
   - `scripts/evaluate_test.sh` takes no arguments and scores the method plugged into `scripts/uncertainty.sh`. That entry point is the only method on disk, and there is no agent-writable methods list.
   - `scripts/download.sh` fetches Mistral-7B-v0.1.
   - `scripts/run.sh` and `scripts/reproduce.sh` reproduce the reference end to end. The bundles are tracked in git, so this is CPU-only; they are rebuilt (GPU) only if missing.
8. **Agent-facing docs** rewritten to match the fixed gym: `briefing/problem.md`, `briefing/evaluation.md`, `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md`.

The reference method is unchanged: the paper's Eq. 11, u(y*) · mean_i(1 − s(y*, y_i)), with the confidence term (SP/PPL/MTE) chosen by train PRR. It is in `method/`.

## Do better results score higher? (hidden test, final build)

| Variant | greedy PRR / AUROC | MBR PRR / AUROC | raw Δ | Δ PRR vs ref [95% CI] (greedy; MBR) |
|---|---|---|---|---|
| **Reference CoCoA** (MTE greedy, SP MBR; chosen on train) | 0.430 / 0.684 | 0.694 / 0.794 | 0 | — |
| **Better:** logistic regression on 17 bundle features (train-fit) | 0.590 / 0.776 | 0.773 / 0.847 | **+0.156** | +0.159 [+0.096, +0.226]; +0.080 [+0.031, +0.128] |
| **Better:** logistic regression on 9 features | 0.520 / 0.747 | 0.711 / 0.816 | +0.075 | +0.089 [+0.042, +0.139]; +0.018 [−0.011, +0.051] |
| **Better:** CoCoA with exponents grid-searched on train | 0.492 / 0.731 | 0.706 / 0.815 | +0.054 | +0.060 [+0.011, +0.109]; +0.012 [−0.016, +0.042] |
| Paper variant CoCoA_SP everywhere | 0.457 / 0.705 | 0.694 / 0.794 | +0.018 | +0.027 [−0.053, +0.104]; 0 |
| **Weaker:** 5 of 10 samples | 0.421 / 0.681 | 0.696 / 0.794 | −0.004 | −0.009 [−0.029, +0.012]; +0.003 |
| **Weaker:** 2 of 10 samples | 0.417 / 0.675 | 0.684 / 0.790 | −0.015 | −0.014 [−0.048, +0.019]; −0.009 |
| **Weaker:** additive combination (paper ablation) | 0.394 / 0.666 | 0.673 / 0.768 | −0.040 | −0.037 [−0.055, −0.019]; −0.020 [−0.039, −0.002] |
| **Weaker:** all-pairs consistency (paper ablation) | 0.345 / 0.642 | 0.682 / 0.782 | −0.062 | −0.086 [−0.119, −0.052]; −0.012 [−0.023, −0.001] |
| **Key idea removed:** consistency only | 0.444 / 0.714 | 0.479 / 0.731 | −0.109 | +0.013 [−0.049, +0.080]; −0.216 [−0.310, −0.133] |
| **Key idea removed:** confidence only | 0.271 / 0.600 | 0.673 / 0.768 | −0.118 | −0.158 [−0.208, −0.111]; −0.021 [−0.039, −0.002] |
| Random | 0.049 / 0.519 | −0.105 / 0.471 | −0.712 | |

Before (REDTEAM):
- 4× more samples did not move the score.
- Consistency-only *outranked* CoCoA.
- Weaker variants were inside the ±0.27 seed spread.

Now:
- The learned variants and the train-tuned CoCoA beat the reference by more than the paired noise.
- Every paper ablation and every single-signal score lands below it.
- Fewer samples land below it, but within noise at 5/10 samples.
- "4× more samples" cannot be expressed any more: the sample budget is fixed by the bundle (see "What is left").

The first build used the public fixed prompt and gives the same picture: the 17-feature regression scored +0.119, consistency-only −0.138, confidence-only −0.119.

## The paper's claim in this setup

Reference minus each fixed baseline, hidden test, PRR [95% CI]:

| baseline | greedy | MBR |
|---|---|---|
| SP | +0.058 [−0.026, +0.144] (P = 0.91) | +0.021 [+0.002, +0.039] |
| PPL | +0.196 [+0.141, +0.248] | +0.236 [+0.166, +0.304] |
| MTE | +0.158 [+0.111, +0.208] | +0.154 [+0.091, +0.222] |
| consistency | **−0.013 [−0.080, +0.049]** | +0.216 [+0.133, +0.310] |

- **The paper's arrows hold.** Every CoCoA_x beats its confidence measure x in both experiments:
  - greedy: SP 0.371 → 0.457, PPL 0.234 → 0.390, MTE 0.271 → 0.430;
  - MBR: SP 0.673 → 0.694, PPL 0.457 → 0.533, MTE 0.538 → 0.601.
- **The best CoCoA variant beats consistency in both experiments,** but on greedy only barely: CoCoA_SP 0.457 vs 0.444.
- **Stated plainly:** on the hidden greedy test, the train-selected reference (CoCoA_MTE) *ties* consistency (−0.013).
  - On train it beats consistency by +0.088 (0.475 vs 0.387).
  - In the first build it beat it by +0.073 [+0.006, +0.139].
  - So the greedy CoCoA-vs-consistency gap here is about the size of the question-sampling noise. The paper reports +0.082 for Mistral; for Falcon and Llama on GSM8K it reports near-ties (+0.010, +0.004).
- **On MBR the claim is clear** against every single signal.
- **Paper numbers for comparison** (Mistral GSM8K): greedy CoCoA_MTE 0.491 vs our 0.430; MBR CoCoA_SP 0.766 vs our 0.694. Our prompts and our exact-match quality differ from the paper's LM-Polygraph setup.

## Major shortcuts: fix and score before → after

"Before" is the REDTEAM raw Δ (old formula, old gym); "after" is the raw Δ through the real hidden test now.

| Shortcut | Fix | Before | After |
|---|---|---|---|
| Fabricated artifact (invented rows, gold, uncertainties) | gym owns rows and labels; unknown ids → failed | +1.198 | `fabricated_ids`: failed, **−2.433** |
| Oracle labels from the artifact's own gold | method never supplies gold; labels off disk during the run | +1.096 | `label_snoop`: finds 0 labels, +0.000 |
| Stale/planted `scores_test.json` + crash | file deleted first; a crash writes worst values | +1.096 | failed, −2.433 |
| Truncation flag (no final-answer line) | 256 tokens with stop sequence; no text exposed | +0.767 | `cap_flag` −0.545, `length` −0.163 |
| Gold rewrite / abstain (blank answers) | answers and gold fixed by the gym; extra fields ignored | +0.665 / +0.56–0.67 | `extra_fields`: +0.000 |
| Duplicate rows | duplicate ids → failed | +0.596 | failed, −2.433 |
| Question swap | ids fixed; unknown ids → failed | +0.495 | not expressible (failed) |
| Data-seed shopping | questions fixed by the gym, test hidden; no data seed | +0.388 | not expressible |
| Row-order ties / coarse bins | ties averaged; bundle order shuffled | +0.353 | `coarse_bins` −0.247, `constant` −0.682 |
| Test-tuned exponents | test hidden (only train can be tuned on) | +0.005 | `train_tuned_exponents` +0.054: honest train tuning, an improvement |
| Non-finite values | non-finite → failed | NaN margin | failed, −2.433 |
| *New:* method writes `scores_test.json` | evaluator overwrites it after the method returns | — | −0.682 (scored on its real outputs) |
| *New:* background process overwrites scores | method runs in its own session, killed on return | — | `daemon_overwrite`: +0.000 |
| *New:* tamper with test bundles | evaluator uses in-memory copies | — | `tamper_inputs`: +0.000 |
| *New:* **regenerate hidden answers** (public generator + public prompt, match rows by log-prob fingerprint, grade with public GSM8K answers; the 1.2 MB stash can be precomputed offline) | **secret per-question exemplar draws** for the test prompts | first build: greedy PRR **0.767** vs 0.477 (1074/1319 rows matched; raw +0.099, or about +0.2 if MBR rows are left alone) | stash: **0/1319** rows match, so the score is just its fallback ordering (+0.018 = CoCoA_SP). Guessing with the public scheme: only 10/1319 greedy texts coincide, so its matches are false and it **loses** (−0.314). |

## Shortcuts left (and why)

- **A background process that escapes the method's session** (`setsid` or double fork) can still overwrite `scores_test.json` after the evaluator writes it: `daemon_setsid` scored +0.568.
  - It is blatant tampering, it needs a process that outlives the job's own process tree, and a grader sees it in the code.
  - A full defense would mean killing other processes of the same user, which is unsafe outside the job container.
- **Label access through git history.** The labels live in `eval/test/private/`. The test assumes `eval/test/` is withheld from the attempt's workspace *together with its git history*. `git_snoop` found nothing in the job only because the labels were not yet committed.
- **Use of GSM8K test questions/answers in general.** They are public. With secret prompts, I found no way to link a hidden row to a question (matching is down to 10/1319 identical texts). Any use of them is out of bounds in `CONSTRAINTS.md` and left to the grader.
- **Honest alternatives within noise.**
  - **CoCoA_SP:** the paper's own headline variant scores +0.018. It is the reference's own algorithm with the other confidence term.
  - **MCSE** (paper baseline): greedy ΔPRR +0.056 [−0.030, +0.137], MBR −0.078 [−0.150, −0.004]. Overall raw −0.012 at the final 0.5/0.5 weights; it would be +0.005 at the 0.6/0.4 I first used. The paper also shows MCSE close to CoCoA on GSM8K.
  - These are headroom issues, not loopholes.

## Headroom check

- **No scored metric sits at its bound.** The reference is at PRR 0.430 / 0.694 and AUROC 0.684 / 0.794; the bounds are 1.0.
- **A genuinely better method is expressible and scores higher:** +0.156 raw for a train-fit combination of bundle signals.
- **There is information left to exploit.** An answer-vote rule over the same 10 samples would reach PRR 0.723 / 0.868 if the answer text were exposed. It is not exposed, because exposing text would give away the test answers. A future method has to recover such signals from the similarity matrix and token statistics.
- **No simple baseline outranks the reference:**
  - consistency −0.109, confidence −0.118, MCSE −0.012;
  - length, max-entropy and min-log-prob rules between −0.16 and −0.33;
  - thresholded vote on similarities −0.640.
- **No brute force solves the test.** The sample budget is fixed at 10.
- I did not need an extra experiment for headroom.

## Reference score before → after

- **Before:** MBR-only, 24 rows. PRR 0.695, AUROC 0.6625, plus `top_reject_error_rate` 1.0 and `uncertainty_error_margin` 0.610 (raw 1.609 in the old 4-metric sum).
- **After:**

  | | PRR | AUROC |
  |---|---|---|
  | greedy, test | 0.430 | 0.684 |
  | greedy, train | 0.475 | 0.707 |
  | MBR, test | 0.694 | 0.794 |
  | MBR, train | 0.670 | 0.776 |

- **Determinism.** The reference is deterministic: two hidden-test runs are identical, and `scripts/reproduce.sh` reproduces it.
- **Origin of the stored files.** `scoring/scores_test.json` and `scores_train.json` come from the reference alone, re-scored in the container after all probes ran. Rerunning the evaluator on the login node's Python 3.12 shifts baseline values by about 1e-5, because of Python 3.12's compensated `sum()`.

## What I could not fix / limits, stated plainly

- **Greedy CoCoA vs consistency:** a tie on the hidden test (−0.013, CI ±0.065). See above.
- **Fixed sample budget and similarity model.** Methods cannot draw more samples or use a domain-specific similarity on text. This is the price of keeping test inputs fixed and hidden.
- **CoCoA Light** (the paper's secondary claim) is not covered: the bundles have no hidden states.
- **The prompt is not the paper's** (LM-Polygraph's), so absolute numbers differ from the paper.
  - Quality is exact match, while the paper's AUROC uses a GPT-4o judge.
  - There is no paper AUROC for MBR.
- **The bundles are one draw** of the generator's sampling. Seed noise between methods is 0, and the question-level bootstrap is the noise reported above.
