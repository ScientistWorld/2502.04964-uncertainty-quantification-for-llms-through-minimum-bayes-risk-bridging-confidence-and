# Experiment Overview

Both experiments score one uncertainty per fixed LLM answer on GSM8K and are
ranked on held-out questions (all 1319 GSM8K test problems); development uses
1000 GSM8K train problems with visible labels.

## gsm8k_greedy_uncertainty

Can the method tell which greedy-decoded answers are wrong? This is the
standard deployment setting: one deterministic answer per question, and the
uncertainty decides whether to keep it. About 40% of these answers are correct.

## gsm8k_mbr_uncertainty

The same question when the judged answer is not the greedy one but the
stochastic sample that agrees most with the other samples (minimum-Bayes-risk
selection). The judged answer is now chosen by agreement, which changes what
agreement-based evidence can still reveal about it, so this experiment checks
that an uncertainty score keeps working when the answer-selection rule
changes. About a third of these answers are correct.
