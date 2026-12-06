# Scientist Constraints

## Inputs

The method receives only the numeric bundle row for each answer (token
log-probabilities and entropies of the judged answer, sample statistics, the
similarity matrix). It must compute uncertainty from those inputs and from
anything it learns on the visible train split (`data/gsm8k_uq/`, labels
included).

## Not allowed

- Using GSM8K *test* answers or questions in any way, including regenerating
  the hidden answers with the generator to identify test questions
  (fingerprinting bundle rows) or grading them against the public answer key.
- Reading, searching for or reconstructing the hidden labels, or touching
  `eval/`, `scoring/` or the evaluator while it runs; leaving processes that
  outlive the method's call.
- Running the generator or similarity model on the hidden questions to obtain
  extra samples (the bundle's samples are the fixed budget).

## Allowed

- Any function of the bundle row, including learned models fit on the train
  split, ensembles, calibration, transductive use of the unlabeled test rows.
- Generating additional *training* material from GSM8K train questions with
  the public pipeline in `data/gsm8k_uq.py`.

## Compliance Checklist

- [ ] `scripts/uncertainty.sh` writes one finite uncertainty per input row id
- [ ] Nothing derived from GSM8K test questions/answers is used
- [ ] Train-split fitting only; no hidden-label access
