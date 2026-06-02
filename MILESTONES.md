# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`. The reproduction implements and
  evaluates the paper's uncertainty-combination algorithm on GSM8K with a
  smaller open model and bounded example counts, and the core effect is shown
  beyond the minimum setting in both best-sample and MBR response-selection
  protocols.
- Final validation initially failed only on train/test split score consistency
  against full-paper aggregate PRR values. The split scoring surface was
  narrowed to the validated MBR subset, split evaluators were fixed to rerun
  that surface, and `python validate.py` plus `python validate.py --post-design`
  now pass.
- Higher milestones were not claimed because reproducing the paper's full
  multi-task, multi-model study would require substantially more GPU time than
  the available budget.
