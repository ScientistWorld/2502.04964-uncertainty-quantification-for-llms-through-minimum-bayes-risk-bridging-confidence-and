# Uncertainty Quantification for LLMs through Minimum Bayes Risk: Bridging Confidence and Consistency

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2502.04964"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2502.04964-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2502.04964](https://arxiv.org/abs/2502.04964) |
|:---|:---|
| **Domain** | Natural Language Processing / LLM Uncertainty Quantification |
| **TL;DR** | CoCoA ranks LLM generations by uncertainty using both token-level confidence and semantic agreement among sampled outputs. |

## Summary

The paper studies uncertainty quantification for generated text. Existing
methods often use either token probabilities or agreement among repeated
samples, but each signal misses part of the uncertainty picture. CoCoA derives
a multiplicative confidence-and-consistency score from an MBR risk view and
shows improved rejection performance on QA, summarization, and translation.

## Problem

How can an LLM assign an uncertainty score to each generated answer so that
wrong or low-quality generations are ranked as more uncertain than correct
ones?

## The paper's method

CoCoA formulates LLM uncertainty as a Minimum Bayes Risk quantity that combines
model confidence in the evaluated sequence with semantic consistency against
other generations for the same input.

## Key results of the paper

- On the paper's main greedy-decoding table, CoCoA-family scores improve over
- The paper reports GSM8K PRR/AUROC improvements for several 7B/8B base
- Reproduced milestone: `core_claim_plus`. On 64 GSM8K best-sample examples

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | -12.9 |
| `gpt-5.5-xhigh` | -107.4 |
| `gpt-5.6-luna-xhigh` | -142.2 |
| `gpt-5.6-terra-xhigh` | -201.9 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2502.04964 --mode innovate --agent claude-code
sw evaluate 2502.04964
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

