"""Build the hidden-test GSM8K uncertainty bundles (gym construction step).

Questions: all 1319 problems of the GSM8K *test* split.
Prompts: 8 exemplars per question from GSM8K train problems (same pool and
format as the train bundles), drawn with a key derived from the secret in
eval/test/private/secret.txt, so the exact test prompts -- and hence the exact
test answers -- cannot be regenerated from public code.
Outputs:
  eval/test/bundle_{greedy,mbr}.jsonl          numeric method inputs (no text)
  eval/test/private/labels_{greedy,mbr}.json   correctness per bundle row id
  eval/test/private/index_{greedy,mbr}.json    bundle row id -> GSM8K test index
  eval/test/private/generations.jsonl          exemplar ids, texts, answers, statistics
  eval/test/private/secret.txt                 seed of the prompts, row ids and row order

The hidden evaluator removes eval/test/private/ from disk while a method runs.
Needs a GPU and the models fetched by scripts/download.sh. Resumable; only
run when (re)building the gym, never by the hidden test.
"""
import argparse
import json
import random
import secrets
from pathlib import Path

from data.gsm8k_uq import (DEFAULT_CE, DEFAULT_MODEL, attach_prompts, bundle_rows, exemplar_pool, load_gsm8k,
                           run_generation, write_jsonl)

HERE = Path(__file__).resolve().parent
PRIVATE = HERE / "private"
SHORT = {"gsm8k_greedy_uncertainty": "greedy", "gsm8k_mbr_uncertainty": "mbr"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/downloads/gsm8k/test.jsonl")
    p.add_argument("--exemplar-source", default="data/downloads/gsm8k/train.jsonl")
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--ce-path", default=DEFAULT_CE)
    p.add_argument("--max-rows", type=int, default=240)
    p.add_argument("--device", default=None, help="e.g. cuda:0 (default: first GPU)")
    args = p.parse_args()

    PRIVATE.mkdir(parents=True, exist_ok=True)
    secret_path = PRIVATE / "secret.txt"
    if not secret_path.exists():
        secret_path.write_text(secrets.token_hex(16) + "\n")
    secret_hex = secret_path.read_text().strip()

    rows = load_gsm8k(args.dataset)
    attach_prompts(rows, exemplar_pool(args.exemplar_source), f"test-{secret_hex}")
    records = run_generation(rows, PRIVATE / "generations.jsonl", args.model_path, args.ce_path,
                             seed=int(secret_hex[:8], 16), max_rows=args.max_rows, device=args.device)
    bundles = bundle_rows(records, random.Random(int(secret_hex, 16)))
    for exp, b in bundles.items():
        s = SHORT[exp]
        write_jsonl(HERE / f"bundle_{s}.jsonl", b["rows"])
        (PRIVATE / f"labels_{s}.json").write_text(json.dumps(b["labels"], indent=0, sort_keys=True) + "\n")
        (PRIVATE / f"index_{s}.json").write_text(json.dumps(b["index"], indent=0, sort_keys=True) + "\n")
        acc = sum(b["labels"].values()) / len(b["labels"])
        print(f"[test] {exp}: {len(b['rows'])} rows, accuracy {acc:.3f}", flush=True)


if __name__ == "__main__":
    main()
