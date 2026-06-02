# Research Direction

## Research Problem

This benchmark concerns uncertainty quantification for LLM-generated answers:
given a fixed generated output, assign a scalar score that makes unreliable
answers easy to reject.

## Core Contribution

The relevant research direction is combining model-internal confidence signals
with cross-sample agreement or semantic stability signals. Improvements should
address how to estimate, calibrate, or combine these uncertainty signals.

## Approach Scope

Scientists may modify the uncertainty score, the similarity estimator, the
sampling strategy used for uncertainty estimation, or calibration of the final
score. The scored answer generation protocol and dataset should remain fixed.

## Out of Bounds

- Switching to a larger or instruction-tuned generator to improve answer
  accuracy instead of uncertainty quality.
- Replacing uncertainty quantification with supervised correctness prediction
  trained on GSM8K test labels.
- Changing the problem to reranking many generated answers by answer quality.
  Each benchmark split scores uncertainty for the response selected by that
  experiment's fixed protocol.
