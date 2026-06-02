import argparse
import json
from pathlib import Path

from data.gsm8k import extract_gsm8k_answer
from eval.metrics import auroc, mean, prr


SLICE = "test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="?", default="checkpoints/cocoa_gsm8k/predictions.jsonl")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--experiment", default="gsm8k_greedy_uncertainty")
    parser.add_argument("--max-rows", type=int, default=None, help="Evaluate only the first N artifact rows before splitting.")
    parser.add_argument(
        "--methods",
        default=None,
        help="Optional comma-separated assertion of train-scored methods. Must match scores_train.json exactly.",
    )
    parser.add_argument("--replace", action="store_true", help="Replace scores_test.json instead of merging this experiment.")
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split_rows(rows: list[dict]) -> list[dict]:
    return [row for index, row in enumerate(rows) if index % 2 == 1]


def answer_quality(row: dict) -> float:
    gold = extract_gsm8k_answer(str(row.get("gold", "")))
    raw_prediction = row.get("prediction")
    if raw_prediction is None:
        raw_prediction = row.get("response", "")
    prediction = extract_gsm8k_answer(str(raw_prediction))
    return 1.0 if prediction and prediction == gold else 0.0


def train_methods(path: str | Path, experiment: str) -> list[str]:
    train_path = Path(path)
    if not train_path.exists():
        raise FileNotFoundError(f"{train_path} is required so test scores mirror the train-scored method set.")
    scores = json.loads(train_path.read_text())
    try:
        results = scores["experiments"][experiment]["results"]
    except KeyError as exc:
        raise KeyError(f"{train_path} does not contain train results for experiment {experiment!r}.") from exc
    methods = sorted(results.keys())
    if not methods:
        raise ValueError(f"{train_path} has no train-scored methods for experiment {experiment!r}.")
    return methods


def available_uncertainty_keys(rows: list[dict]) -> set[str]:
    discovered: set[str] = set()
    for row in rows:
        discovered.update(row.get("uncertainties", {}).keys())
    if not discovered:
        raise ValueError("No uncertainty scores found in prediction artifact.")
    return discovered


def selected_uncertainty_keys(rows: list[dict], expected: list[str], methods: str | None) -> list[str]:
    if methods:
        requested = sorted(method.strip() for method in methods.split(",") if method.strip())
        if requested != expected:
            raise ValueError(
                "--methods must match the method keys already present in scores_train.json; "
                f"requested={requested}, train={expected}"
            )
    available = available_uncertainty_keys(rows)
    missing = [method for method in expected if method not in available]
    if missing:
        raise ValueError(f"Prediction artifact is missing train-scored uncertainty methods: {missing}")
    return expected


def main() -> None:
    args = parse_args()
    expected_methods = train_methods(args.train_scores, args.experiment)
    rows = read_jsonl(args.predictions)
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise ValueError("--max-rows must be positive")
        rows = rows[: args.max_rows]
    rows = split_rows(rows)
    if not rows:
        raise ValueError("Test split is empty.")

    qualities = [answer_quality(row) for row in rows]
    errors = [0 if quality >= 0.5 else 1 for quality in qualities]

    result_rows = {}
    for key in selected_uncertainty_keys(rows, expected_methods, args.methods):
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
        scores = {"slice": SLICE, "experiments": {}}
    else:
        scores = json.loads(out_path.read_text())
        scores.setdefault("experiments", {})
    scores["slice"] = SLICE
    scores["experiments"][args.experiment] = {
        "slice": SLICE,
        "split": "odd_artifact_rows",
        "results": result_rows,
    }
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
