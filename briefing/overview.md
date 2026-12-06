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
- This gym reproduces the GSM8K setting with one of the paper's own models
  (Mistral-7B-v0.1 base, 8-shot chain-of-thought, 10 samples at T=1.0 /
  top-k 50, RoBERTa-large STS-B cross-encoder) on all 1319 GSM8K test
  questions (hidden) and 1000 train questions (visible).
- Reproduced milestone: `core_claim_plus`. Hidden-test PRR of the reference
  CoCoA: greedy 0.430 (SP 0.371, MTE 0.271, consistency 0.444), MBR 0.694
  (SP 0.673, MTE 0.538, consistency 0.479); every CoCoA variant beats its own
  confidence measure in both protocols.
