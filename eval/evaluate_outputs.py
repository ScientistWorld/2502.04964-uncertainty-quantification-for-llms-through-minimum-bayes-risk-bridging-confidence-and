import argparse
import json
from pathlib import Path

from data.gsm8k import extract_gsm8k_answer
from eval.metrics import auroc, mean, prr


KNOWN_UNCERTAINTIES = [
    "sp",
    "ppl",
    "mte",
    "consistency",
    "cocoa_sp",
    "cocoa_ppl",
    "cocoa_mte",
]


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


def answer_quality(row: dict) -> float:
    gold = extract_gsm8k_answer(str(row.get("gold", "")))
    raw_prediction = row.get("prediction")
    if raw_prediction is None:
        raw_prediction = row.get("response", "")
    prediction = extract_gsm8k_answer(str(raw_prediction))
    return 1.0 if prediction and prediction == gold else 0.0


def uncertainty_keys(rows: list[dict]) -> list[str]:
    discovered: set[str] = set()
    for row in rows:
        discovered.update(row.get("uncertainties", {}).keys())
    ordered = [key for key in KNOWN_UNCERTAINTIES if key in discovered]
    ordered.extend(sorted(discovered - set(KNOWN_UNCERTAINTIES)))
    if not ordered:
        raise ValueError("No uncertainty scores found in prediction artifact.")
    return ordered


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.predictions)
    qualities = [answer_quality(row) for row in rows]
    errors = [0 if quality >= 0.5 else 1 for quality in qualities]

    result_rows = {}
    for key in uncertainty_keys(rows):
        uncertainties = [float(row["uncertainties"][key]) for row in rows]
        result_rows[key] = {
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
