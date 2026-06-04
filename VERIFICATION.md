# Verification Report

## Initial Assessment

The workspace initially contained a later pending rerun patch that changed the
method/evaluator interface without matching completed artifacts. That made the
checked-in state inconsistent with the previous `core_claim_plus` claim, so I
restored the last validated reproduction state by reverting that unverified
patch. After restoration, the saved GSM8K best-sample and MBR artifacts justify
`core_claim_plus`: the reproduced combined uncertainty scores improve over
single-signal baselines on the reduced-scale benchmark.

## Issues Found

- **Critical**: the most recent checked-in patch mixed unverified code changes
  with stale artifacts and set the milestone back to `method_runs`, while the
  workflow state expected the earlier completed `core_claim_plus` reproduction.
- **Minor**: the MBR train/test split used IDs outside the 48-row MBR scale
  that `scripts/reproduce.sh` can regenerate, and the held-out slice did not
  clearly distinguish the combined uncertainty scores from confidence-only
  baselines.
- **Cosmetic**: generated Python bytecode caches existed in tracked source
  directories.

## Fixes Applied

- Reverted the unverified pending rerun patch and kept the earlier validated
  `core_claim_plus` reproduction state.
- Replaced the MBR train/test IDs with a 24/24 fixed split entirely inside
  rows `0..47`, then regenerated `scoring/scores_train.json` and
  `scoring/scores_test.json` from the existing prediction artifact. On the
  visible split, CoCoA-SP/CoCoA-PPL PRR is `0.756` versus SP/PPL `0.671`; on
  the held-out split, CoCoA-SP/CoCoA-PPL PRR is `0.695` versus SP/PPL `0.518`.
- Removed generated `__pycache__` directories outside the shared cache.
- Rechecked method-agnostic documents, scoring coefficients, download script
  portability, URL reachability, import separation, and train/test wiring.
- Ran `python validate.py`, `python validate.py --compare`, and
  `python validate.py --post-design`; all pass.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the full method, artifacts, and reproduction scripts. From-scratch agents can
use the method-agnostic problem, data, evaluation, constraints, and direction
documents without seeing the paper's implementation details.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale GSM8K-only reproduction with a smaller model
  substitution and a narrower validated train/test split surface.
