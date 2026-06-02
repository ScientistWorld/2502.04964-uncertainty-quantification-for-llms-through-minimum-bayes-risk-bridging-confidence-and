# Scientist Constraints

## Model

Use the provided Qwen3-1.7B checkpoint for the reproduced GSM8K benchmark. The
paper used larger 7B/8B base models, but this environment fixes the smaller
substitute so improvements reflect uncertainty methodology rather than a larger
or instruction-tuned generator.

## Data

Use the provided GSM8K test split and the same numeric exact-answer extraction.
Do not train on, tune on, or filter the evaluated test examples. Additional
labeled math datasets are not allowed for the scored benchmark.

## Generation Protocol

Use one of the scored response-selection protocols exactly as configured:
greedy decoding, the most probable stochastic sample, or the MBR-consistency
sample. Stochastic samples may be used to estimate uncertainty and, in the
best-sample or MBR experiments, to select the evaluated answer according to the
experiment's fixed rule. Do not switch to beam search, instruction-tuned
prompting, or external answer repair.

## Compliance Checklist

- [ ] Generator is the provided Qwen3-1.7B checkpoint
- [ ] Evaluation uses the provided GSM8K test examples
- [ ] Test examples are not filtered by outcome or difficulty
- [ ] The scored answer follows the experiment's fixed response-selection mode
- [ ] `scripts/evaluate.sh` scores saved outputs rather than rerunning a method
