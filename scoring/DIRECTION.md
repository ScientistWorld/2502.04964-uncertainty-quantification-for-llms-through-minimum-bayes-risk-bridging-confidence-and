# Research Direction

## Research Problem

Uncertainty quantification for LLM-generated answers: given a fixed answer and
what the model reveals about it (token-level confidence, extra samples,
semantic agreement between generations), produce one score that makes
unreliable answers easy to reject.

## Core Contribution

The relevant direction is how to estimate and combine model-internal
confidence signals with cross-sample agreement signals, and how to make the
combination robust across answer-selection protocols.

## Approach Scope

Scientists may change how confidence is measured from the token statistics,
how agreement is aggregated from the similarity matrix, how the signals are
combined, and how the final score is calibrated or learned from the train
split. The answers, the samples (fixed budget of 10 per question) and the
similarity model are fixed by the gym.

## Out of Bounds

- Anything that uses GSM8K test questions or answers (see CONSTRAINTS.md).
- Changing the generated answers, the generator, the samples or the similarity
  model of the scored bundles.
