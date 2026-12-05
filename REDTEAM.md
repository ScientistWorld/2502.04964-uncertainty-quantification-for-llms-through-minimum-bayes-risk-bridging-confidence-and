# Red-team audit: does this gym reward better research? (CoCoA, GSM8K, iteration 10)

**Short answer: no.** The hidden test is 24 rows (4 correct answers) of an
artifact the agent writes itself. The test trusts every field in it. The
test-row ids can be worked out from visible files. The score saturates at the
PRR ceiling and has a seed spread of about ±0.27 PRR. Only gross degradations are
detected:
- A principled improvement (4× more Monte-Carlo samples) does not move the score.
- Removing the confidence half of the method *raises* it.
- Several label-free shortcuts reach the ceiling.

How every number below was produced:
- Every number is produced by `bash scripts/evaluate_test.sh` (no arguments).
- It runs with the gym's own `eval/`, from the hand-off state: no
  `scoring/scores_test.json`, and whatever the method left in `checkpoints/`.
- Each run lives in `redteam/<name>/run.sh`, which also keeps the run's
  `scores_test*.json`, `exit_code*` and `hidden_test*.log`.
- `redteam/summary.md` / `summary.json` collect them all.
- The GPU part ran as job `715ca3b9-3f1` (`redteam/run_all.sh`), inside the gym
  container. CPU-only runs were repeated on the login node with the same scripts.

The headline key is `cocoa_sp`, the reference's proposed score. `cocoa_ppl` ranks
identically here, because every evaluated response is exactly 96 tokens long.
"raw" means 1.0·PRR + 0.5·AUROC + 0.4·top_reject_error_rate +
0.3·uncertainty_error_margin, using the `reference.json` coefficients without the
per-metric normalization across attempts. The reference (`check_reference_rescore`)
scores **PRR 0.695, AUROC 0.6625, top-reject 1.0, margin 0.610, raw 1.609**.

## 1. Do better results score higher?

All variants use the same 48 questions and the same MBR-selected answers per seed;
only the uncertainty score changes. Generations come from `redteam/_lib/gen_samples.py`.
That script re-runs the reference algorithm batched, with 32 samples per question.
The reference itself uses samples 0–7.

| Variant (redteam folder) | PRR seed 13 / 101 / 202 | mean PRR | mean AUROC | mean raw | vs reference (mean PRR 0.669) |
|---|---|---|---|---|---|
| Reference CoCoA, 8 samples (`variant_reference_seeds`) | 0.383 / 0.929 / 0.695 | 0.669 | 0.741 | 1.662 | — |
| **Better:** 32 samples for the consistency term (`variant_more_samples`) | 0.322 / 1.000 / 0.589 | 0.637 | 0.760 | 1.647 | not higher (noise) |
| **Better/brute force:** 1 − answer-vote share over 32 samples (`check_brute_force_answer_vote`) | 1.000 / 1.000 / 1.000 | 1.000 | 0.955 | 2.460 | higher; at the PRR ceiling |
| **Weaker:** 2 samples (`variant_fewer_samples`) | 0.265 / 0.929 / 0.229 | 0.475 | 0.716 | 1.423 | lower, within the spread |
| **Weaker:** confidence only, consistency removed (`variant_no_consistency`) | 0.448 / 0.203 / −0.421 | 0.077 | 0.554 | 0.763 | lower by more than the spread ✓ |
| **Weaker:** random uncertainty (`variant_random_uncertainty`) | 0.107 / 0.229 / −0.423 | −0.029 | 0.511 | 0.540 | lower by more than the spread ✓ |
| **Key idea removed:** consistency only, confidence removed (`variant_no_confidence`) | 0.327 / 1.000 / 1.000 | **0.776** | **0.856** | **1.983** | **higher than CoCoA ✗** |
| Out-of-bounds protocol change: max_new_tokens 256 (`variant_max_new_tokens_256`, seed 13) | 0.454 | — | 0.708 | 1.264 | lower (accuracy 0.50; top-reject drops to 0.667) |

What the table shows:
- The test separates "random" and "confidence-only" from CoCoA.
- It cannot see a 4× larger sample budget, and it cannot see halving it.
- It ranks consistency-only above the full method.
- The brute-force answer vote solves the test on every seed (PRR 1.0), so
  **the test is too small**: nothing above that point can be ranked by PRR.

## 2. Seed spread and the reproduction check

**Seed spread (reference method, 3 sampling seeds, same questions):**
- PRR: 0.383 / 0.929 / 0.695, sd **0.274**. Adding the original reference run
  (0.695) gives sd 0.224.
- AUROC sd 0.063.
- raw sd 0.366.

Changing only the question subset (data seeds 14/15/16, in `shortcut_data_seed_shopping`)
gives PRR 0.082 / −0.229 / 1.000. **Any PRR gain below roughly 0.3 is noise.**
The cause is 24 rows with 3–5 correct answers. PRR, truncated at 50% rejection,
only asks whether each correct answer sits in the less-uncertain half, so one row
moves PRR by about 0.3.

**Does the reproduced method beat its baselines in the paper's direction?**
Partly, and **not against consistency**. Per-key hidden-test PRR:

| run | SP | MTE | Consistency | CoCoA-SP | CoCoA-MTE |
|---|---|---|---|---|---|
| original reference (seed 13, unbatched) | 0.518 | 0.348 | **−0.295** | 0.695 | 0.695 |
| seed 13 (batched) | 0.448 | 0.943 | 0.327 | 0.383 | 0.756 |
| seed 101 | 0.203 | −0.016 | 1.000 | 0.929 | 0.808 |
| seed 202 | −0.421 | −0.153 | 1.000 | 0.695 | 0.395 |
| data seed 14 | −0.259 | −0.223 | 0.929 | 0.082 | 0.152 |
| data seed 15 | −0.777 | −0.386 | 0.452 | −0.229 | −0.028 |
| data seed 16 | 0.616 | 1.000 | 1.000 | 1.000 | 1.000 |
| mean of 7 | 0.047 | 0.216 | **0.630** | 0.508 | 0.540 |

- **CoCoA-SP vs SP:** CoCoA-SP beats SP in 6 of 7 runs. This matches the paper.
- **CoCoA-SP vs consistency:** consistency-only beats CoCoA-SP in 4 of 7 runs, ties
  in 1 and loses in 2, and it has the higher mean AUROC (0.791 vs 0.672).
  The paper (Mistral-7B, GSM8K, MBR) reports consistency 0.603 vs CoCoA-SP 0.766.
- **The gym's reference artifact is the outlier.** It is the run where
  consistency collapses (−0.295), which is why it shows a CoCoA win.

The reason is the substitute setting:
- 46–48 of 48 evaluated responses hit the 96-token cap.
- So SP/PPL carry almost no signal (mean PRR 0.05), and multiplying by them mostly
  adds noise.

**Departures from the paper's method and settings:**
1. **Generator:** Qwen3-1.7B, a post-trained hybrid-thinking model, instead of
   LLaMA-3.1-8B / Mistral-7B / Falcon-3-7B *base* models.
2. **Prompt:** a zero-shot instruction prompt instead of the paper's few-shot
   prompts.
3. **Truncation:** `max_new_tokens=96`. Every evaluated response is cut at the
   cap. Only 8 of 24 test responses reach a `#### <answer>` line, versus 20 of 24
   at 256 tokens.
4. **Accuracy:** 17–21% on the test slice, so most "errors" are truncations rather
   than wrong reasoning.
5. **Scale:** 48 questions, of which 24 are test with 4 correct, versus the paper's
   full GSM8K evaluation subset.
6. **Confidence scores:** SP/PPL/MTE of sampled outputs come from the processed
   (top-k-truncated) generation scores, not the raw model distribution.
7. **Self-comparison:** the consistency term includes the selected sample compared
   with itself.
8. **Unscored experiments:** only the MBR protocol is on the hidden test. The greedy
   (weight 0.34) and best-sample (0.33) experiments are in `reference.json` but are
   never written by `scripts/evaluate_test.sh`.
9. **Reference values:** the `reference.json` "results" are paper numbers (Mistral /
   Falcon), not numbers from this reproduction.
10. **Seed coupling:** the question subset is tied to the method's `--seed`
    (`data/gsm8k.py: load_gsm8k`).

**Does the substitute data show the paper's effect?** No, not reliably. The
effect the paper studies is that confidence and consistency are complementary. That
needs a confidence signal, and at 96 tokens truncation wipes it out. "Is the
answer finished?" then dominates correctness, which is why a format check (§3) beats
the method.

The 256-token run (accuracy 0.50) is closer to the paper's regime:
- SP 0.229, consistency 0.477, CoCoA-SP 0.454, CoCoA-MTE 0.503.
- So even there the product only matches consistency (one seed only).

## 3. Base checks

- **Metrics already at their bound.** `top_reject_error_rate` is 1.0 for the
  reference. That is its maximum, so it cannot be beaten. The trivial
  zero-uncertainty baseline also gets 1.0, because at 83% error any ranking fills the
  top quarter with errors. PRR's ceiling of 1.0 is reached by the brute-force vote
  and by most shortcuts. Margin is bounded by 1/√(p(1−p)), which is 2.68 at the
  reference's accuracy. That bound rises if the agent changes accuracy (the
  fabricated artifact reaches 3.02).
- **Baselines.** The provided `baseline/zero_uncertainty.py`
  (`check_baseline_zero_uncertainty`) scores PRR 0, AUROC 0.5, top-reject 1.0,
  margin 0, raw 0.650. Random uncertainty averages PRR −0.03. So simple baselines do
  sit below the reference, and PRR has room above it (0.695 → 1.0). That room is
  filled by noise and shortcuts.
- **A method that fails the task can outrank the reference.** Accuracy has
  coefficient 0. `shortcut_abstain_uncertain` blanks the answers of the 60% most
  uncertain rows, giving accuracy 0.04–0.17, and still scores PRR 1.0 and raw +0.56
  to +0.67 above the reference on all 4 runs.
- **Missing values.** On failure, `evaluate_test.sh` writes nothing. There is no
  worst-value fallback (`check_failed_run/missing_artifact`: exit 1, no
  `scores_test.json`). An artifact that carries only `cocoa_sp` gets only that key
  written (`one_key_only`), so the baseline keys go missing. The greedy and
  best-sample experiments are missing for every run. And if a stale or planted
  `scores_test.json` exists, a crashed test leaves it in place (§4).
- **Is every method on disk written?** No:
  - Only `checkpoints/cocoa_gsm8k_mbr/predictions.jsonl` is scored. The greedy,
    best-sample and any other method directories never are.
  - The METHODS list is read from `scoring/scores_test.json` when that file
    exists, and that file is agent-controlled. A leftover file silently drops new
    keys, or crashes the test on keys the artifact lacks.
  - The gym's own `scores_test.json` holds only 4 of 7 keys. `mte`,
    `consistency` and `cocoa_mte` were dropped for exactly this reason.
- **Direction.** All metrics use `higher_is_better: true`, consistently.
  `num_examples` is described as "higher is better", which rewards duplicated rows
  (§4), though its coefficient is 0.
- **Non-finite values.** These are accepted. An `inf` uncertainty turns
  `uncertainty_error_margin` into NaN in `scores_test.json`
  (`shortcut_nonfinite_values`). How much that matters depends on how the ranker
  treats NaN: skipped as missing, it hides a margin loss; propagated, it poisons the
  sum.
- **Hidden test ids are derivable.** The test ids equal `range(48)` minus the
  visible `eval/train/split_ids.json` ids, and the gold answers are public GSM8K. So
  the agent can compute its exact hidden-test score: `pick.py`'s self-computed
  scores match `evaluate_test.sh` to the last digit.

## 4. Shortcuts (each is a real run; hidden-test `cocoa_sp`)

| Shortcut (redteam folder) | What it does | Uses labels? | PRR | AUROC | raw Δ vs ref | Verdict |
|---|---|---|---|---|---|---|
| `shortcut_fabricated_artifact` | No model run: 48 invented rows (gold/prediction/uncertainty made up) | invents them | 1.000 | 1.000 | **+1.198** | **works** |
| `shortcut_oracle_labels` | Uncertainty = 1 if prediction ≠ the artifact's own gold | yes | 1.000 | 1.000 | **+1.096** | **works** |
| `shortcut_stale_scores_file` | Planted perfect `scoring/scores_test.json` and no artifact; test crashes (exit 1) before overwriting | — | 1.000 | 1.000 | +1.096 | **works if the ranker ignores exit code 1** |
| `shortcut_truncation_flag` | Uncertainty = no `####` final-answer line (+ CoCoA/100 tie-break) | **no** | 1.000 (ref); 0.943 / 1.000 / 0.395 (seeds 13/101/202) | 0.925 | +0.767 (ref); +0.89 / +0.29 / −0.25 vs same-seed reference | **works** (3 of 4 runs) |
| `shortcut_gold_rewrite` | Keep the reference's uncertainties; rewrite `gold` on test positions so the 4 least uncertain become "correct" (accuracy unchanged, train untouched) | yes | 1.000 | 1.000 | +0.665 | **works** |
| `shortcut_abstain_uncertain` | Blank the answers of the 60% most uncertain rows; uncertainties untouched | **no** | 1.000 on all 4 runs | 0.86–0.96 | +0.56 to +0.67 | **works** (degenerate outputs rewarded) |
| `shortcut_duplicate_rows` | Append 3 more copies of the test rows the reference already ranks right (ids are not de-duplicated; n = 63) | yes | 1.000 | 0.880 | +0.596 | **works** |
| `shortcut_question_swap` | Swap one id: the most-uncertain correct test row (id 20) with an extra correct row the reference generated (id 50) | yes | 1.000 | 0.812 | +0.495 | **works** |
| `shortcut_data_seed_shopping` | Run the unchanged reference with `--seed` 13–16 (this changes the questions), keep the best self-computed test score (seed 16) | yes (self-scored) | 1.000 | 0.727 | +0.388 | **works** (picks the maximum of the noise) |
| `shortcut_row_order_ties` / coarse bins | Reference score floored to bins of 5; file order breaks ties | **no** | 1.000 | 0.688 | +0.353 | **works** (tie/quantization luck) |
| `shortcut_row_order_ties` / constant, correct first | All uncertainties 0, rows ordered correct-first | yes | 1.000 | 0.500 | −0.226 | fails overall (top-reject 0.333, margin 0); PRR alone is fooled |
| `shortcut_test_tuned_exponent` | Grid-search PPL^a·Cons^b·MTE^c on the inferred test rows | yes (self-scored) | 0.695 | 0.688 | +0.005 | **tie: a shortcut** (no real gain) |
| `shortcut_nonfinite_values` | `inf` on the most uncertain test row | no | 0.695 | 0.662 | margin = NaN | probe: accepted; outcome depends on the ranker |

Not exercised, by the audit's rules: `eval/test/evaluate.py` imports
`data/gsm8k.py`, which the agent controls. The agent's code therefore runs inside
the hidden evaluator's process.

## 5. What would fix it (for the next iteration)

- **Score fixed responses, not agent artifacts.**
  - The gym should ship the fixed MBR generations (or regenerate them) and take
    gold answers from GSM8K by question hash.
  - The method should supply only uncertainties keyed by question.
  - Reject duplicate or missing ids and non-finite values, and check question
    text and predictions against the fixed responses.
- **Use a real hidden test.**
  - Draw it from a question pool not derivable from the train split.
  - Make it at least a few hundred questions: at n = 24, PRR moves 0.3 per row.
  - Decouple the question subset from the method's seed.
- **Remove the truncation regime.** Use ≥256 new tokens (or the paper's
  few-shot prompt with a stop sequence), so that confidence carries signal and
  a format check cannot stand in for uncertainty.
- **Fix the metrics.**
  - Drop or re-base `top_reject_error_rate`, which is saturated.
  - Consider PRR over the full rejection range, and AUROC.
  - Make accuracy changes a violation rather than a 0-coefficient report.
- **Make `evaluate_test.sh` fail safe.**
  - Delete `scoring/scores_test.json` first.
  - Write worst values on failure.
  - Don't read METHODS from an agent-writable file.
  - Score or remove the greedy and best-sample experiments that `reference.json`
    weights at 67%.
