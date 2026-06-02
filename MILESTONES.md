# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require broader task/model coverage beyond the remaining practical budget, but the packaged environment, scripts, and scores already demonstrate the paper's central claim on a non-trivial scaled setting.
