# Experiment Overview

## gsm8k_greedy_uncertainty

This experiment tests whether a method can attach useful uncertainty scores to
math word-problem answers. The scientific purpose is to determine whether
incorrect answers are ranked as more rejectable than correct answers under a
fixed question-answering evaluation setting. The comparison includes
single-signal confidence, sample-agreement, and graph-agreement uncertainty
scores alongside combined scores.

## gsm8k_best_sample_uncertainty

This experiment tests the same uncertainty-ranking problem when the answer being
judged is chosen from stochastic candidates by model probability. The purpose is
to check whether uncertainty remains useful under a common non-greedy answer
selection setting while preserving the same task, dataset, and scoring rules.

## gsm8k_mbr_uncertainty

This experiment tests uncertainty ranking when the judged answer is selected by
agreement with other stochastic candidates. The purpose is to check whether the
same uncertainty benchmark remains meaningful under a candidate-agreement answer
selection setting and whether combined scores remain useful against graph-based
agreement baselines.
