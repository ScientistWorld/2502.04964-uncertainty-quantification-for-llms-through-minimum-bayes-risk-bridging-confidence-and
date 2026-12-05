"""Train (development) evaluator for GSM8K uncertainty quantification.

Runs the method interface ``bash scripts/uncertainty.sh <experiment> <bundle>
<output>`` on the visible train bundles (data/gsm8k_uq/train_bundle_*.jsonl),
recomputes PRR and AUROC from its output and this directory's own copy of the
train labels, and writes ``scoring/scores_train.json`` (or ``--scores``).
Only ``results.method`` is ranked; the fixed reference baselines (SP, PPL,
MTE, consistency) are reported under ``baselines``. The hidden test uses the
same interface and metrics on held-out questions. An invalid output gets the
worst value of every metric.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUNDLE_DIR = ROOT / "data" / "gsm8k_uq"
ENTRYPOINT = ROOT / "scripts" / "uncertainty.sh"
SLICE = "train"
REJECT_LIMIT = 0.5
EXPERIMENTS = {
    "gsm8k_greedy_uncertainty": "greedy",
    "gsm8k_mbr_uncertainty": "mbr",
}


def mean_quality_curve_area(q_sorted):
    """Trapezoid area of retained mean quality for rejection fractions 0..0.5;
    ``q_sorted`` runs from the most to the least confident prediction."""
    n = len(q_sorted)
    last = int(math.floor(n * REJECT_LIMIT))
    running = sum(q_sorted)
    curve = []
    for k in range(last + 1):
        if k > 0:
            running -= q_sorted[n - k]
        curve.append(running / (n - k))
    return sum((curve[i] + curve[i - 1]) / 2.0 for i in range(1, len(curve))) / n


def ordered_with_ties(q, u):
    idx = sorted(range(len(u)), key=lambda i: u[i])
    res = [0.0] * len(idx)
    start = 0
    while start < len(idx):
        stop = start
        while stop + 1 < len(idx) and u[idx[stop + 1]] == u[idx[start]]:
            stop += 1
        avg = sum(q[idx[t]] for t in range(start, stop + 1)) / (stop - start + 1)
        for t in range(start, stop + 1):
            res[t] = avg
        start = stop + 1
    return res


def prr_score(q, u, anti_oracle=False):
    n = len(q)
    last = int(math.floor(n * REJECT_LIMIT))
    rnd = (sum(q) / n) * last / n
    orc = mean_quality_curve_area(sorted(q, reverse=True))
    if orc - rnd <= 1e-12:
        return 0.0
    area = mean_quality_curve_area(sorted(q)) if anti_oracle else mean_quality_curve_area(ordered_with_ties(q, u))
    return (area - rnd) / (orc - rnd)


def auroc_score(q, u):
    wrong = [u[i] for i in range(len(q)) if q[i] < 0.5]
    right = sorted(u[i] for i in range(len(q)) if q[i] >= 0.5)
    if not wrong or not right:
        return 0.5
    import bisect
    total = 0.0
    for w in wrong:
        lo = bisect.bisect_left(right, w)
        hi = bisect.bisect_right(right, w)
        total += lo + 0.5 * (hi - lo)
    return total / (len(wrong) * len(right))


def fixed_baselines(row):
    lp = row["evaluated"]["token_logprobs"]
    ent = row["evaluated"]["token_entropies"]
    sim = row["similarity"]
    others = range(1, len(sim))
    return {
        "sp": -sum(lp),
        "ppl": -sum(lp) / max(1, len(lp)),
        "mte": sum(ent) / max(1, len(ent)),
        "consistency": sum(1.0 - sim[0][j] for j in others) / max(1, len(sim) - 1),
    }


def read_method_output(path: Path, ids):
    wanted = set(ids)
    got = {}
    if not path.is_file():
        return None, "method wrote no output file"
    for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            return None, f"line {n}: not JSON"
        if not isinstance(rec, dict):
            return None, f"line {n}: not an object"
        rid, val = rec.get("id"), rec.get("uncertainty")
        if rid not in wanted or rid in got:
            return None, f"line {n}: unknown or duplicate id {rid!r}"
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return None, f"line {n}: non-finite or non-numeric uncertainty {val!r}"
        got[rid] = float(val)
    if len(got) != len(wanted):
        return None, f"output covers {len(got)} of {len(wanted)} rows"
    return got, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(ROOT / "scoring" / "scores_train.json"))
    args = ap.parse_args()
    out_path = Path(args.scores)
    if out_path.exists():
        out_path.unlink()

    report = {"slice": SLICE, "experiments": {}}
    with tempfile.TemporaryDirectory(prefix="uq_train_") as tmp:
        for exp, short in EXPERIMENTS.items():
            bundle = BUNDLE_DIR / f"train_bundle_{short}.jsonl"
            rows = [json.loads(x) for x in bundle.read_text().splitlines() if x.strip()]
            labels = json.loads((HERE / f"labels_{short}.json").read_text())
            ids = [r["id"] for r in rows]
            q = [float(labels[i]) for i in ids]
            results, baselines = {}, {}
            base = [fixed_baselines(r) for r in rows]
            for key in ("sp", "ppl", "mte", "consistency"):
                u = [b[key] for b in base]
                baselines[key] = {"prr": prr_score(q, u), "auroc": auroc_score(q, u)}
            out = Path(tmp) / f"{short}_out.jsonl"
            print(f"[train] running method on {exp}", flush=True)
            proc = subprocess.run(["bash", str(ENTRYPOINT), exp, str(bundle), str(out)], cwd=str(ROOT))
            if proc.returncode != 0:
                got, reason = None, f"method exited with code {proc.returncode}"
            else:
                got, reason = read_method_output(out, ids)
            if got is None:
                results["method"] = {"prr": prr_score(q, q, anti_oracle=True), "auroc": 0.0}
                print(f"[train] {exp}: method FAILED ({reason}); worst values", flush=True)
            else:
                u = [got[i] for i in ids]
                results["method"] = {"prr": prr_score(q, u), "auroc": auroc_score(q, u)}
            report["experiments"][exp] = {
                "slice": SLICE,
                "status": "failed" if got is None else "ok",
                "failure_reason": reason if got is None else "",
                "num_examples": len(ids),
                "accuracy": sum(q) / len(q),
                "results": results,
                "baselines": baselines,
            }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
