# Paper's Method

## Key Contribution

CoCoA formulates LLM uncertainty as a Minimum Bayes Risk quantity that combines
model confidence in the evaluated sequence with semantic consistency against
other generations for the same input.

## Approach

For each input, the model first produces an evaluated answer, usually by greedy
decoding. It also samples several alternative answers from the same model
distribution. A semantic similarity model scores the evaluated answer against
each sampled answer. The consistency uncertainty is the average dissimilarity:
`mean(1 - similarity)`.

The model-confidence uncertainty is computed from token probabilities of the
evaluated answer, such as sequence negative log probability, length-normalized
negative log probability, or mean token entropy. CoCoA multiplies this
confidence uncertainty by the consistency uncertainty. The method therefore
marks an output as highly uncertain only when it is both low-confidence under
the model and semantically unstable across samples.

The paper also proposes CoCoA Light, which trains a small MLP on unlabeled
held-out inputs to predict the sampling-based consistency term from hidden
state embeddings. This reproduction focuses on the sampling-based CoCoA method,
which is the central algorithm.

## Main Claims

The primary claim is that multiplying confidence and consistency produces
better uncertainty rankings than using confidence-only, consistency-only, or
prior hybrid uncertainty scores. A secondary claim is that the consistency term
can be approximated by a lightweight auxiliary model with little performance
loss.
