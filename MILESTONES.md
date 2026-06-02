# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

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

## Stop Justification
- Not stopped.
