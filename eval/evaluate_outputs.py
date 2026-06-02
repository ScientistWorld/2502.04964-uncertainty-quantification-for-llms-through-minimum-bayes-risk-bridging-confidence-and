import argparse
import json
from pathlib import Path

from eval.metrics import auroc, mean, prr


METHOD_MAP = {
    "qwen3_sp": "sp",
    "qwen3_ppl": "ppl",
    "qwen3_mte": "mte",
    "qwen3_consistency": "consistency",
    "qwen3_cocoa_sp": "cocoa_sp",
    "qwen3_cocoa_ppl": "cocoa_ppl",
    "qwen3_cocoa_mte": "cocoa_mte",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="?", default="checkpoints/cocoa_gsm8k/predictions.jsonl")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--experiment", default="gsm8k_greedy_uncertainty")
    parser.add_argument("--replace", action="store_true", help="Replace scores.json instead of merging this experiment.")
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.predictions)
    qualities = [float(row["quality"]) for row in rows]
    errors = [0 if quality >= 0.5 else 1 for quality in qualities]

    result_rows = {}
    for method_name, key in METHOD_MAP.items():
        uncertainties = [float(row["uncertainties"][key]) for row in rows]
        result_rows[method_name] = {
            "prr": prr(qualities, uncertainties),
            "auroc": auroc(errors, uncertainties),
            "accuracy": mean(qualities),
            "num_examples": len(rows),
        }

    out_path = Path(args.scores)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.replace or not out_path.exists():
        scores = {"experiments": {}}
    else:
        scores = json.loads(out_path.read_text())
        scores.setdefault("experiments", {})
    scores["experiments"][args.experiment] = {"results": result_rows}
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
