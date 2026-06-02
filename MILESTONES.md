# Reproduction Milestones

**Current: core_claim**

## Progress Log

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
- Stopping at `core_claim`: the central CoCoA effect is demonstrated in a non-trivial GSM8K setting, while broader QA/NMT/SUM coverage would require substantially more GPU time than the remaining budget should risk.
