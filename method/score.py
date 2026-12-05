"""Reference uncertainty method: CoCoA (Confidence x Consistency).

Implements Eq. (11) of the paper for each bundle row:

    U_CoCoA(y*|x) = u(y*|x) * (1/M) * sum_i (1 - s(y*, y_i))

* u(y*|x) is a model-confidence uncertainty of the evaluated answer y*,
  computed from its token log-probabilities / entropies:
    sp  : -log p(y*|x)              (sum of negative token log-probs)
    ppl : -log p(y*|x) / |y*|       (length-normalised)
    mte : mean token entropy
* s(y*, y_i) is the semantic similarity (cross-encoder, in [0, 1]) between
  the evaluated answer and the i-th of the M stochastic samples; the bundle's
  ``similarity[0][i]`` holds it (index 0 is the evaluated answer).

Which confidence term is used per experiment is read from method/config.json
(chosen on the train split by method/fit.py).

Interface (called by scripts/uncertainty.sh):
    python -m method.score --experiment E --input bundle.jsonl --output out.jsonl
writes one JSON line {"id": ..., "uncertainty": ...} per input row.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CONFIG = Path(__file__).with_name("config.json")


def confidence_uncertainty(row: dict, kind: str) -> float:
    lp = row["evaluated"]["token_logprobs"]
    ent = row["evaluated"]["token_entropies"]
    if kind == "sp":
        return -sum(lp)
    if kind == "ppl":
        return -sum(lp) / max(1, len(lp))
    if kind == "mte":
        return sum(ent) / max(1, len(ent))
    raise ValueError(f"unknown confidence term {kind!r}")


def consistency_uncertainty(row: dict) -> float:
    sim = row["similarity"]
    m = len(sim) - 1
    return sum(1.0 - sim[0][i] for i in range(1, m + 1)) / max(1, m)


def cocoa(row: dict, kind: str) -> float:
    return confidence_uncertainty(row, kind) * consistency_uncertainty(row)


def load_config() -> dict:
    if CONFIG.exists():
        return json.loads(CONFIG.read_text())
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    cfg = load_config()
    kind = cfg.get(args.experiment, cfg.get("default", "sp"))
    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    with Path(args.output).open("w") as handle:
        for row in rows:
            handle.write(json.dumps({"id": row["id"], "uncertainty": cocoa(row, kind)}) + "\n")


if __name__ == "__main__":
    main()
