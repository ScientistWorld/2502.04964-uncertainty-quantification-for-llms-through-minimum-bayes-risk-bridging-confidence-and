# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 22:31] - core_claim
- Implemented and evaluated the paper's sampling-based CoCoA uncertainty score: confidence uncertainty multiplied by Monte Carlo semantic consistency uncertainty.
- Reproduced the core claim on GSM8K with an accessible Qwen3-1.7B model substitution: in the best-sample setup, CoCoA-SP improves PRR over both SP-only and consistency-only uncertainty.
- Packaged reusable method, baseline, evaluation, download, and reproduce scripts; `python validate.py --compare` passes.

## Stop Justification
- Stopping at `core_claim`: the central CoCoA effect is demonstrated in a non-trivial GSM8K setting, while broader QA/NMT/SUM coverage would require substantially more GPU time than the remaining budget should risk.
