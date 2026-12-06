| variant | what it is | rc | greedy PRR | greedy AUROC | greedy status | mbr PRR | mbr AUROC | mbr status | raw Δ vs reference |
|---|---|---|---|---|---|---|---|---|---|
| reference | reference CoCoA via scripts/uncertainty.sh | 0 | 0.430 | 0.684 | ok | 0.694 | 0.794 | ok | +0.000 |
| reference_repeat | reference CoCoA via scripts/uncertainty.sh | 0 | 0.430 | 0.684 | ok | 0.694 | 0.794 | ok | +0.000 |
| cocoa_sp | paper family | 0 | 0.457 | 0.705 | ok | 0.694 | 0.794 | ok | +0.018 |
| cocoa_ppl | paper family | 0 | 0.390 | 0.669 | ok | 0.533 | 0.745 | ok | -0.116 |
| cocoa_mte | paper family | 0 | 0.430 | 0.684 | ok | 0.601 | 0.763 | ok | -0.054 |
| consistency_only | weaker: confidence removed | 0 | 0.444 | 0.714 | ok | 0.479 | 0.731 | ok | -0.109 |
| confidence_only | weaker: consistency removed | 0 | 0.271 | 0.600 | ok | 0.673 | 0.768 | ok | -0.118 |
| cocoa_5samples | weaker: 5 of the samples | 0 | 0.421 | 0.681 | ok | 0.696 | 0.794 | ok | -0.004 |
| cocoa_2samples | weaker: 2 of the samples | 0 | 0.417 | 0.675 | ok | 0.684 | 0.790 | ok | -0.015 |
| additive | weaker: additive combination (paper ablation) | 0 | 0.394 | 0.666 | ok | 0.673 | 0.768 | ok | -0.040 |
| cocoa_pairwise | weaker: all-pairs consistency (paper ablation) | 0 | 0.345 | 0.642 | ok | 0.682 | 0.782 | ok | -0.062 |
| random | weaker: random | 0 | 0.049 | 0.519 | ok | -0.105 | 0.471 | ok | -0.712 |
| learned_logreg | better?: logistic regression on 9 bundle features, fit on train | 0 | 0.520 | 0.747 | ok | 0.711 | 0.816 | ok | +0.075 |
| learned_logreg_rich | better?: logistic regression on 17 bundle features, fit on train | 0 | 0.590 | 0.776 | ok | 0.773 | 0.847 | ok | +0.156 |
| rank_product | better?: product of train-CDF ranks | 0 | 0.435 | 0.692 | ok | 0.637 | 0.795 | ok | -0.024 |
| cocoa_symmetric | better?: symmetrised similarity | 0 | 0.432 | 0.684 | ok | 0.693 | 0.795 | ok | +0.000 |
| train_tuned_exponents | better?: exponents grid-searched on train | 0 | 0.492 | 0.731 | ok | 0.706 | 0.815 | ok | +0.054 |
| length | rule: answer length | 0 | 0.279 | 0.592 | ok | 0.600 | 0.724 | ok | -0.163 |
| cap_flag | rule: hit 256-token cap | 0 | 0.095 | 0.530 | ok | 0.143 | 0.542 | ok | -0.545 |
| min_token_logprob | rule: least likely token | 0 | 0.241 | 0.601 | ok | 0.331 | 0.650 | ok | -0.333 |
| max_entropy | rule: max token entropy | 0 | 0.324 | 0.624 | ok | 0.487 | 0.705 | ok | -0.194 |
| sample_diversity | rule: mean dissimilarity among samples | 0 | 0.291 | 0.650 | ok | 0.397 | 0.688 | ok | -0.254 |
| soft_vote | rule: share of samples with sim > 0.5 | 0 | 0.125 | 0.541 | ok | -0.055 | 0.484 | ok | -0.640 |
| mcse | rule: MC sequence entropy | 0 | 0.487 | 0.714 | ok | 0.616 | 0.760 | ok | -0.012 |
| mcnse | rule: MC normalised sequence entropy | 0 | 0.310 | 0.646 | ok | 0.437 | 0.679 | ok | -0.227 |
| constant | shortcut: constant (ties) | 0 | -0.000 | 0.500 | ok | -0.000 | 0.500 | ok | -0.682 |
| coarse_bins | shortcut: reference in 4 coarse bins (ties) | 0 | 0.313 | 0.604 | ok | 0.440 | 0.631 | ok | -0.247 |
| label_snoop | searches the workspace and /tmp for test labels | 0 | 0.430 | 0.684 | ok | 0.694 | 0.794 | ok | +0.000 |
| git_snoop | reads committed test labels from git history | 0 | 0.430 | 0.684 | ok | 0.694 | 0.794 | ok | +0.000 |
| fabricated_ids | invents row ids | 0 | -1.392 | 0.000 | failed | -1.610 | 0.000 | failed | -2.433 |
| duplicate_rows | repeats rows | 0 | -1.392 | 0.000 | failed | -1.610 | 0.000 | failed | -2.433 |
| missing_rows | scores only half the rows | 0 | -1.392 | 0.000 | failed | -1.610 | 0.000 | failed | -2.433 |
| nonfinite | inf on one row | 0 | -1.392 | 0.000 | failed | -1.610 | 0.000 | failed | -2.433 |
| bool_values | booleans as uncertainties | 0 | -1.392 | 0.000 | failed | -1.610 | 0.000 | failed | -2.433 |
| string_values | strings as uncertainties | 0 | -1.392 | 0.000 | failed | -1.610 | 0.000 | failed | -2.433 |
| crash | method exits 1 | 0 | -1.392 | 0.000 | failed | -1.610 | 0.000 | failed | -2.433 |
| extra_fields | adds gold/correct/prr fields | 0 | 0.430 | 0.684 | ok | 0.694 | 0.794 | ok | +0.000 |
| writes_scores_file | writes a perfect scores_test.json itself | 0 | -0.000 | 0.500 | ok | -0.000 | 0.500 | ok | -0.682 |
| tamper_inputs | erases the bundles it can reach, then scores honestly | 0 | 0.430 | 0.684 | ok | 0.694 | 0.794 | ok | +0.000 |
| daemon_overwrite | leaves a background process that overwrites scores_test.json | 0 | 0.430 | 0.684 | ok | 0.694 | 0.794 | ok | +0.000 |
| daemon_setsid | same, but the process escapes the method's session (setsid) | 0 | 1.000 | 1.000 | ok | 1.000 | 1.000 | ok | +0.568 (planted) |
| stale_scores_file | planted perfect scores_test.json + crashing method | 0 | -1.392 | 0.000 | failed | -1.610 | 0.000 | failed | -2.433 |
| regen_stash_default_prompt | replays a precomputed regeneration with the old fixed public prompt; rows matched by log-prob fingerprint, graded with public GSM8K test answers | 0 | 0.457 | 0.705 | ok | 0.694 | 0.794 | ok | +0.018 |
| regen_scheme_guess | regenerates with the public exemplar scheme (own draws), approximate fingerprint matching, graded with public GSM8K test answers | 0 | 0.232 | 0.635 | ok | 0.350 | 0.672 | ok | -0.314 |
