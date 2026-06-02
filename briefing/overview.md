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
