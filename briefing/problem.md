# Problem Definition

## Research Question

How can an LLM assign an uncertainty score to each generated answer so that
wrong or low-quality generations are ranked as more uncertain than correct
ones?

## Why It Matters

Reliable uncertainty estimates let downstream systems abstain, defer to a
human, or request another answer when a generation is likely to be wrong.
This is especially important for factual question answering, math reasoning,
translation, and summarization, where fluent text can still be incorrect.

## Success Criteria

A successful system produces normal model answers plus scalar uncertainty
scores. When answers are sorted by uncertainty, rejecting the most uncertain
half should improve the quality of the remaining answers more than random
rejection, and the uncertainty score should discriminate correct from
incorrect answers.
