# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-04 23:15] - method_runs
- Continuation audit found that sampled-token confidence had been derived from
  generation scores after sampling warpers, rather than from a clean forward
  pass under the base model distribution.
- Refactored the method to recompute SP, PPL, and MTE from unwarped model
  logits for every selected candidate and sample.
- Added DegMat-style sample graph uncertainty as a paper baseline and prepared
  a fresh bounded GPU reproduction job; `core_claim` will be reclaimed only
  after the corrected artifacts are generated and scored.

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

## Stop Justification
- Not stopped. A corrected confidence-scoring reproduction job is being
  submitted before restoring a higher milestone claim.
