# Problem Definition

## Research Question

How can one assign an uncertainty score to each answer an LLM generates so
that wrong answers are ranked as more uncertain than correct ones?

## Why It Matters

Reliable uncertainty estimates let downstream systems abstain, defer to a
human, or request another answer when a generation is likely to be wrong.
This matters most for reasoning tasks such as math word problems, where a
fluent chain of thought can still end in a wrong number.

## Setting

The answers are fixed: a base LLM has answered GSM8K questions with a few-shot
chain-of-thought prompt, and for each answer the gym provides what the model
itself reveals (token probabilities and entropies of the answer, statistics of
extra samples drawn from the model, and semantic similarities between the
answer and those samples). The task is to turn this into one uncertainty per
answer.

## Success Criteria

When answers are sorted by uncertainty, rejecting the most uncertain ones
should raise the accuracy of the retained answers as close to the oracle as
possible (PRR), and the score should separate correct from incorrect answers
(AUROC), on held-out questions.
