import argparse
import json
from pathlib import Path

from data.gsm8k import extract_gsm8k_answer
from eval.metrics import auroc, mean, prr, top_reject_error_lift, uncertainty_error_margin


SLICE = "train"
SPLIT_IDS = Path(__file__).with_name("split_ids.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="?", default="checkpoints/cocoa_gsm8k/predictions.jsonl")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    parser.add_argument("--experiment", default="gsm8k_greedy_uncertainty")
    parser.add_argument("--max-rows", type=int, default=None, help="Evaluate only the first N artifact rows before splitting.")
    parser.add_argument(
        "--methods",
        default=None,
        help="Comma-separated uncertainty methods to score, or 'all'. Defaults to all keys present in the artifact.",
    )
    parser.add_argument("--replace", action="store_true", help="Replace scores_train.json instead of merging this experiment.")
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split_rows(rows: list[dict], experiment: str) -> list[dict]:
    split_ids = json.loads(SPLIT_IDS.read_text())
    if experiment not in split_ids:
        raise ValueError(f"No train split IDs configured for experiment: {experiment}")
    wanted = set(split_ids[experiment])
    selected = [row for row in rows if row.get("id") in wanted]
    missing = sorted(wanted - {row.get("id") for row in selected})
    if missing:
        raise ValueError(f"Prediction artifact is missing train split IDs for {experiment}: {missing[:10]}")
    return selected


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
    if not discovered:
        raise ValueError("No uncertainty scores found in prediction artifact.")
    return sorted(discovered)


def selected_uncertainty_keys(rows: list[dict], methods: str | None) -> list[str]:
    available = uncertainty_keys(rows)
    if not methods or methods.lower() == "all":
        return available
    requested = [method.strip() for method in methods.split(",") if method.strip()]
    missing = [method for method in requested if method not in available]
    if missing:
        raise ValueError(f"Prediction artifact is missing uncertainty scores: {missing}")
    return [method for method in available if method in set(requested)]


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.predictions)
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise ValueError("--max-rows must be positive")
        rows = rows[: args.max_rows]
    rows = split_rows(rows, args.experiment)
    if not rows:
        raise ValueError("Train split is empty.")

    qualities = [answer_quality(row) for row in rows]
    errors = [0 if quality >= 0.5 else 1 for quality in qualities]

    result_rows = {}
    for key in selected_uncertainty_keys(rows, args.methods):
        uncertainties = [float(row["uncertainties"][key]) for row in rows]
        result_rows[key] = {
            "prr": prr(qualities, uncertainties),
            "auroc": auroc(errors, uncertainties),
            "top_reject_error_lift": top_reject_error_lift(qualities, uncertainties),
            "uncertainty_error_margin": uncertainty_error_margin(qualities, uncertainties),
            "accuracy": mean(qualities),
            "num_examples": len(rows),
        }

    out_path = Path(args.scores)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.replace or not out_path.exists():
        scores = {"slice": SLICE, "experiments": {}}
    else:
        scores = json.loads(out_path.read_text())
        scores.setdefault("experiments", {})
    scores["slice"] = SLICE
        scores["experiments"][args.experiment] = {
        "slice": SLICE,
        "split": "fixed_train_ids",
        "results": result_rows,
    }
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
