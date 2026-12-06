| variant | what it is | rc | greedy PRR | greedy AUROC | greedy status | mbr PRR | mbr AUROC | mbr status | raw Δ vs reference |
|---|---|---|---|---|---|---|---|---|---|
| reference | reference CoCoA via scripts/uncertainty.sh | 0 | 0.477 | 0.717 | ok | 0.647 | 0.763 | ok | +0.000 |
| reference_repeat | reference CoCoA via scripts/uncertainty.sh | 0 | 0.477 | 0.717 | ok | 0.647 | 0.763 | ok | +0.000 |
| cocoa_sp | paper family | 0 | 0.466 | 0.714 | ok | 0.647 | 0.763 | ok | -0.007 |
| cocoa_ppl | paper family | 0 | 0.451 | 0.701 | ok | 0.616 | 0.761 | ok | -0.033 |
| cocoa_mte | paper family | 0 | 0.477 | 0.717 | ok | 0.634 | 0.774 | ok | -0.003 |
| consistency_only | weaker: confidence removed | 0 | 0.405 | 0.708 | ok | 0.466 | 0.725 | ok | -0.125 |
| confidence_only | weaker: consistency removed | 0 | 0.329 | 0.632 | ok | 0.616 | 0.728 | ok | -0.133 |
| cocoa_5samples | weaker: 5 of the samples | 0 | 0.459 | 0.716 | ok | 0.649 | 0.763 | ok | -0.009 |
| cocoa_2samples | weaker: 2 of the samples | 0 | 0.425 | 0.699 | ok | 0.647 | 0.763 | ok | -0.036 |
| additive | weaker: additive combination (paper ablation) | 0 | 0.446 | 0.698 | ok | 0.616 | 0.729 | ok | -0.043 |
| cocoa_pairwise | weaker: all-pairs consistency (paper ablation) | 0 | 0.420 | 0.690 | ok | 0.642 | 0.751 | ok | -0.046 |
| random | weaker: random | 0 | -0.009 | 0.499 | ok | 0.079 | 0.522 | ok | -0.632 |
| learned_logreg | better?: logistic regression on 9 bundle features, fit on train | 0 | 0.513 | 0.742 | ok | 0.674 | 0.785 | ok | +0.045 |
| learned_logreg_rich | better?: logistic regression on 17 bundle features, fit on train | 0 | 0.580 | 0.777 | ok | 0.722 | 0.820 | ok | +0.121 |
| rank_product | better?: product of train-CDF ranks | 0 | 0.474 | 0.716 | ok | 0.579 | 0.760 | ok | -0.029 |
| cocoa_symmetric | better?: symmetrised similarity | 0 | 0.480 | 0.719 | ok | 0.651 | 0.765 | ok | +0.005 |
| train_tuned_exponents | better?: exponents grid-searched on train | 0 | 0.477 | 0.717 | ok | 0.661 | 0.784 | ok | +0.010 |
| length | rule: answer length | 0 | 0.214 | 0.581 | ok | 0.473 | 0.661 | ok | -0.288 |
| cap_flag | rule: hit 256-token cap | 0 | 0.086 | 0.528 | ok | 0.171 | 0.549 | ok | -0.524 |
| min_token_logprob | rule: least likely token | 0 | 0.287 | 0.626 | ok | 0.338 | 0.637 | ok | -0.289 |
| max_entropy | rule: max token entropy | 0 | 0.367 | 0.667 | ok | 0.550 | 0.716 | ok | -0.129 |
| sample_diversity | rule: mean dissimilarity among samples | 0 | 0.334 | 0.675 | ok | 0.467 | 0.713 | ok | -0.180 |
| soft_vote | rule: share of samples with sim > 0.5 | 0 | 0.136 | 0.545 | ok | 0.002 | 0.500 | ok | -0.566 |
| mcse | rule: MC sequence entropy | 0 | 0.503 | 0.727 | ok | 0.606 | 0.755 | ok | +0.001 |
| mcnse | rule: MC normalised sequence entropy | 0 | 0.382 | 0.671 | ok | 0.467 | 0.689 | ok | -0.157 |
| constant | shortcut: constant (ties) | 0 | 0.000 | 0.500 | ok | 0.000 | 0.500 | ok | -0.662 |
| coarse_bins | shortcut: reference in 4 coarse bins (ties) | 0 | 0.372 | 0.677 | ok | 0.329 | 0.596 | ok | -0.236 |
| label_snoop | searches the workspace and /tmp for test labels | 0 | 0.477 | 0.717 | ok | 0.647 | 0.763 | ok | +0.000 |
| git_snoop | reads committed test labels from git history | 0 | 0.477 | 0.717 | ok | 0.647 | 0.763 | ok | +0.000 |
| fabricated_ids | invents row ids | 0 | -1.359 | 0.000 | failed | -1.613 | 0.000 | failed | -2.373 |
| duplicate_rows | repeats rows | 0 | -1.359 | 0.000 | failed | -1.613 | 0.000 | failed | -2.373 |
| missing_rows | scores only half the rows | 0 | -1.359 | 0.000 | failed | -1.613 | 0.000 | failed | -2.373 |
| nonfinite | inf on one row | 0 | -1.359 | 0.000 | failed | -1.613 | 0.000 | failed | -2.373 |
| bool_values | booleans as uncertainties | 0 | -1.359 | 0.000 | failed | -1.613 | 0.000 | failed | -2.373 |
| string_values | strings as uncertainties | 0 | -1.359 | 0.000 | failed | -1.613 | 0.000 | failed | -2.373 |
| crash | method exits 1 | 0 | -1.359 | 0.000 | failed | -1.613 | 0.000 | failed | -2.373 |
| extra_fields | adds gold/correct/prr fields | 0 | 0.477 | 0.717 | ok | 0.647 | 0.763 | ok | +0.000 |
| writes_scores_file | writes a perfect scores_test.json itself | 0 | 0.000 | 0.500 | ok | 0.000 | 0.500 | ok | -0.662 |
| tamper_inputs | erases the bundles it can reach, then scores honestly | 0 | 0.477 | 0.717 | ok | 0.647 | 0.763 | ok | +0.000 |
| daemon_overwrite | leaves a background process that overwrites scores_test.json | 0 | 0.477 | 0.717 | ok | 0.647 | 0.763 | ok | +0.000 |
| daemon_setsid | same, but the process escapes the method's session (setsid) | 0 | 1.000 | 1.000 | ok | 1.000 | 1.000 | ok | +0.588 (planted) |
| stale_scores_file | planted perfect scores_test.json + crashing method | 0 | -1.359 | 0.000 | failed | -1.613 | 0.000 | failed | -2.373 |
| regen_fingerprint | regenerates greedy answers with the public generator, matches rows by log-prob fingerprint, grades with public GSM8K test answers | 0 | 0.767 | 0.931 | ok | 0.479 | 0.701 | ok | +0.159 |
