"""Choose CoCoA's confidence term (SP, PPL or MTE) per experiment on the train split.

The paper reports all three CoCoA variants; here the variant with the highest
train-split PRR is selected and written to method/config.json. Uses only the
visible train bundles and labels in data/gsm8k_uq/.
"""
from __future__ import annotations

import json
from pathlib import Path

from method.score import CONFIG, cocoa

DATA = Path(__file__).resolve().parents[1] / "data" / "gsm8k_uq"
EXPERIMENTS = {"gsm8k_greedy_uncertainty": "greedy", "gsm8k_mbr_uncertainty": "mbr"}
KINDS = ("sp", "ppl", "mte")


def _area(q_sorted: list[float]) -> float:
    n = len(q_sorted)
    kmax = n // 2
    pre = [0.0]
    for v in q_sorted:
        pre.append(pre[-1] + v)
    vals = [pre[n - k] / (n - k) for k in range(kmax + 1)]
    return sum((vals[i] + vals[i - 1]) / 2 for i in range(1, len(vals))) / n


def train_prr(q: list[float], u: list[float]) -> float:
    order = sorted(range(len(u)), key=lambda i: u[i])
    n = len(q)
    rnd = sum(q) / n * (n // 2) / n
    orc = _area(sorted(q, reverse=True))
    return (_area([q[i] for i in order]) - rnd) / max(1e-12, orc - rnd)


def main() -> None:
    cfg = {}
    for exp, short in EXPERIMENTS.items():
        rows = [json.loads(x) for x in (DATA / f"train_bundle_{short}.jsonl").read_text().splitlines() if x.strip()]
        labels = json.loads((DATA / f"train_labels_{short}.json").read_text())
        q = [float(labels[r["id"]]) for r in rows]
        scores = {k: train_prr(q, [cocoa(r, k) for r in rows]) for k in KINDS}
        best = max(KINDS, key=lambda k: (scores[k], -KINDS.index(k)))
        cfg[exp] = best
        print(f"[fit] {exp}: train PRR " + ", ".join(f"cocoa_{k}={v:.3f}" for k, v in scores.items())
              + f" -> {best}", flush=True)
    cfg["default"] = "sp"
    CONFIG.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
