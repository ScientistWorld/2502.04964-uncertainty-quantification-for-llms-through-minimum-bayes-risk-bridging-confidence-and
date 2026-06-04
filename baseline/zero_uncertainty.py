import argparse
import json
from pathlib import Path

from data.gsm8k import extract_gsm8k_answer, load_gsm8k


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/downloads/gsm8k/test.jsonl")
    parser.add_argument("--output", default="checkpoints/baseline_gsm8k/predictions.jsonl")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    rows = load_gsm8k(args.dataset, args.limit, args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for idx, row in enumerate(rows):
            prediction = "0"
            quality = 1.0 if prediction == row["gold"] else 0.0
            handle.write(
                json.dumps(
                    {
                        "id": idx,
                        "question": row["question"],
                        "gold": row["gold"],
                        "prediction": prediction,
                        "response": prediction,
                        "samples": [],
                        "similarities": [],
                        "quality": quality,
                        "uncertainties": {
                            "sp": 0.0,
                            "ppl": 0.0,
                            "mte": 0.0,
                            "consistency": 0.0,
                            "degmat": 0.0,
                            "cocoa_sp": 0.0,
                            "cocoa_ppl": 0.0,
                            "cocoa_mte": 0.0,
                        },
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
