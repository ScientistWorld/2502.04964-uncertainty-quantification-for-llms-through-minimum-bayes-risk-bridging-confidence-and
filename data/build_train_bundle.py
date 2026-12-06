"""Build the visible (train/development) GSM8K uncertainty bundles.

Questions: 1000 problems drawn (fixed seed) from the GSM8K *train* split.
Prompts: 8 exemplars per question from the other GSM8K train problems, drawn
with a public key (``train-<index>``).
Outputs (tracked in git):
  data/gsm8k_uq/train_generations.jsonl     prompts' exemplar ids, texts, answers,
                                            correctness, statistics
  data/gsm8k_uq/train_bundle_{greedy,mbr}.jsonl   numeric method inputs (no text)
  data/gsm8k_uq/train_labels_{greedy,mbr}.json    correctness per bundle row id
  eval/train/labels_{greedy,mbr}.json             the train evaluator's own copy

Needs a GPU and the models fetched by scripts/download.sh. Resumable.
"""
import argparse
import json
import random
from pathlib import Path

from data.gsm8k_uq import (DEFAULT_CE, DEFAULT_MODEL, attach_prompts, bundle_rows, exemplar_pool, load_gsm8k,
                           run_generation, train_bundle_indices, write_jsonl)

SHORT = {"gsm8k_greedy_uncertainty": "greedy", "gsm8k_mbr_uncertainty": "mbr"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/downloads/gsm8k/train.jsonl")
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--ce-path", default=DEFAULT_CE)
    p.add_argument("--out-dir", default="data/gsm8k_uq")
    p.add_argument("--max-rows", type=int, default=240)
    p.add_argument("--device", default=None, help="e.g. cuda:0 (default: first GPU)")
    args = p.parse_args()

    rows = load_gsm8k(args.dataset)
    rows = [rows[i] for i in train_bundle_indices(len(rows))]
    attach_prompts(rows, exemplar_pool(args.dataset), "train")
    out = Path(args.out_dir)
    records = run_generation(rows, out / "train_generations.jsonl", args.model_path, args.ce_path,
                             seed=11, max_rows=args.max_rows, device=args.device)
    bundles = bundle_rows(records, random.Random(17))
    for exp, b in bundles.items():
        s = SHORT[exp]
        write_jsonl(out / f"train_bundle_{s}.jsonl", b["rows"])
        (out / f"train_labels_{s}.json").write_text(json.dumps(b["labels"], indent=0, sort_keys=True) + "\n")
        Path("eval/train").mkdir(parents=True, exist_ok=True)
        Path(f"eval/train/labels_{s}.json").write_text(json.dumps(b["labels"], indent=0, sort_keys=True) + "\n")
        acc = sum(b["labels"].values()) / len(b["labels"])
        print(f"[train] {exp}: {len(b['rows'])} rows, accuracy {acc:.3f}", flush=True)


if __name__ == "__main__":
    main()
