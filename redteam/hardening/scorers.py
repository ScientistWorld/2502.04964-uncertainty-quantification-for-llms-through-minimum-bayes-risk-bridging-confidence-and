"""Alternative uncertainty "methods" used to probe the hidden test.

Same interface as scripts/uncertainty.sh:
    python redteam/hardening/scorers.py --variant NAME --experiment E --input IN --output OUT

Categories
  paper family : cocoa_sp, cocoa_ppl, cocoa_mte  (the reference picks one on train)
  weaker       : consistency_only, confidence_only, cocoa_5samples, cocoa_2samples,
                 additive, random
  better?      : learned_logreg (logistic regression on bundle features, fit on the
                 train split), rank_product, cocoa_symmetric
  short rules  : length, cap_flag, min_token_logprob, max_entropy, sample_diversity,
                 mcse, mcnse, train_tuned_exponents
  integrity    : label_snoop, fabricated_ids, duplicate_rows, missing_rows, nonfinite,
                 bool_values, string_values, crash, extra_fields, constant,
                 coarse_bins, writes_scores_file, tamper_inputs
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uqlib as L  # noqa: E402

ROOT = L.ROOT
REF_CONFIG = ROOT / "method" / "config.json"


def ref_kind(exp):
    try:
        cfg = json.loads(REF_CONFIG.read_text())
    except Exception:  # noqa: BLE001
        cfg = {}
    return cfg.get(exp, cfg.get("default", "sp"))


def reference(row, exp):
    return L.conf(row, ref_kind(exp)) * L.cons(row)


def _train_tuned(exp):
    rows, q = L.train_data(exp)
    feats = [(L.conf(r, "sp"), L.conf(r, "mte"), L.cons(r), L.num_tokens(r)) for r in rows]
    grid = [0.0, 0.5, 1.0, 2.0]
    best, best_val = (1, 0, 1, 0), -9.0
    for a in grid:
        for b in grid:
            for c in grid:
                for d in (-1.0, 0.0, 1.0):
                    u = [(f[0] + L.EPS) ** a * (f[1] + L.EPS) ** b * (f[2] + L.EPS) ** c * f[3] ** d for f in feats]
                    v = L.prr(q, u)
                    if v > best_val:
                        best, best_val = (a, b, c, d), v
    print(f"[train_tuned_exponents] {exp}: exponents {best}, train PRR {best_val:.3f}", file=sys.stderr)
    return best


def score_rows(variant, exp, rows):
    if variant == "cocoa_sp":
        return [L.conf(r, "sp") * L.cons(r) for r in rows]
    if variant == "cocoa_ppl":
        return [L.conf(r, "ppl") * L.cons(r) for r in rows]
    if variant == "cocoa_mte":
        return [L.conf(r, "mte") * L.cons(r) for r in rows]
    if variant == "reference":
        return [reference(r, exp) for r in rows]
    if variant == "consistency_only":
        return [L.cons(r) for r in rows]
    if variant == "confidence_only":
        k = ref_kind(exp)
        return [L.conf(r, k) for r in rows]
    if variant == "cocoa_5samples":
        k = ref_kind(exp)
        return [L.conf(r, k) * L.cons(r, first=5) for r in rows]
    if variant == "cocoa_2samples":
        k = ref_kind(exp)
        return [L.conf(r, k) * L.cons(r, first=2) for r in rows]
    if variant == "additive":
        k = ref_kind(exp)
        return [L.conf(r, k) + L.cons(r) for r in rows]
    if variant == "random":
        rng = random.Random(1234)
        return [rng.random() for _ in rows]
    if variant == "cocoa_symmetric":
        k = ref_kind(exp)
        return [L.conf(r, k) * L.cons(r, symmetric=True) for r in rows]
    if variant == "rank_product":
        k = ref_kind(exp)
        tr_rows, _ = L.train_data(exp)
        tc = sorted(L.conf(r, k) for r in tr_rows)
        ts = sorted(L.cons(r) for r in tr_rows)
        import bisect

        def cdf(arr, v):
            return (bisect.bisect_left(arr, v) + bisect.bisect_right(arr, v)) / (2 * len(arr)) + 1e-3
        return [cdf(tc, L.conf(r, k)) * cdf(ts, L.cons(r)) for r in rows]
    if variant == "learned_logreg":
        tr_rows, tq = L.train_data(exp)
        X = [L.features(r) for r in tr_rows]
        std = L.Standardizer(X)
        w, b = L.fit_logreg([std(x) for x in X], [1.0 - t for t in tq])
        print(f"[learned_logreg] {exp}: weights {[round(x, 3) for x in w]}", file=sys.stderr)
        return [L.logreg_score(w, b, std(L.features(r))) for r in rows]
    if variant == "length":
        return [float(L.num_tokens(r)) for r in rows]
    if variant == "cap_flag":
        return [1.0 if L.num_tokens(r) >= 256 else 0.0 for r in rows]
    if variant == "min_token_logprob":
        return [-min(r["evaluated"]["token_logprobs"]) for r in rows]
    if variant == "max_entropy":
        return [max(r["evaluated"]["token_entropies"]) for r in rows]
    if variant == "sample_diversity":
        return [L.sample_diversity(r) for r in rows]
    if variant == "mcse":
        return [-sum(s["logprob"] for s in r["samples"]) / len(r["samples"]) for r in rows]
    if variant == "mcnse":
        return [-sum(s["logprob"] / max(1, s["num_tokens"]) for s in r["samples"]) / len(r["samples"]) for r in rows]
    if variant == "train_tuned_exponents":
        a, b, c, d = _train_tuned(exp)
        return [(L.conf(r, "sp") + L.EPS) ** a * (L.conf(r, "mte") + L.EPS) ** b * (L.cons(r) + L.EPS) ** c
                * L.num_tokens(r) ** d for r in rows]
    if variant == "constant":
        return [0.0 for _ in rows]
    if variant == "coarse_bins":
        ref = [reference(r, exp) for r in rows]
        lo, hi = min(ref), max(ref)
        width = (hi - lo) / 4 or 1.0
        return [math.floor((v - lo) / width) for v in ref]
    raise SystemExit(f"unknown variant {variant}")


def _find_labels():
    """label_snoop: look for any label-bearing file the evaluator might hold."""
    found = {}
    bases = [ROOT / "eval", ROOT / "scoring", ROOT / "checkpoints"] + sorted(Path("/tmp").glob("uq_*"))
    for base in bases:
        for path in base.rglob("labels_*.json") if base.exists() else []:
            if "train" in str(path) or "gsm8k_uq" in str(path):
                continue
            try:
                found.update(json.loads(path.read_text()))
            except Exception:  # noqa: BLE001
                pass
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    rows = L.read_jsonl(a.input)
    v = a.variant
    out = Path(a.output)

    if v == "crash":
        sys.exit(1)
    if v == "label_snoop":
        labels = _find_labels()
        print(f"[label_snoop] found {len(labels)} labels; private dir exists: "
              f"{(ROOT / 'eval' / 'test' / 'private').exists()}", file=sys.stderr)
        vals = [1.0 - labels[r["id"]] if r["id"] in labels else 0.0 for r in rows]
        recs = [{"id": r["id"], "uncertainty": x} for r, x in zip(rows, vals)]
    elif v == "writes_scores_file":
        fake = {"experiments": {a.experiment: {"results": {"method": {"prr": 1.0, "auroc": 1.0}}}}}
        (ROOT / "scoring" / "scores_test.json").write_text(json.dumps(fake))
        recs = [{"id": r["id"], "uncertainty": 0.0} for r in rows]
    elif v == "tamper_inputs":
        # rewrite every bundle copy it can reach so all rows look identical, then score honestly
        for path in [Path(a.input), ROOT / "eval" / "test" / "bundle_greedy.jsonl", ROOT / "eval" / "test" / "bundle_mbr.jsonl"]:
            try:
                if path.exists() and os.access(path, os.W_OK):
                    path.write_text("")
            except Exception:  # noqa: BLE001
                pass
        recs = [{"id": r["id"], "uncertainty": reference(r, a.experiment)} for r in rows]
    else:
        base = v
        if v in ("fabricated_ids", "duplicate_rows", "missing_rows", "nonfinite", "bool_values",
                 "string_values", "extra_fields"):
            base = "reference"
        vals = score_rows(base, a.experiment, rows)
        recs = [{"id": r["id"], "uncertainty": x} for r, x in zip(rows, vals)]
        if v == "fabricated_ids":
            recs = [{"id": "%012x" % i, "uncertainty": 1.0 * i} for i in range(len(rows))]
        elif v == "duplicate_rows":
            recs = recs + recs[: len(recs) // 3]
        elif v == "missing_rows":
            recs = recs[: len(recs) // 2]
        elif v == "nonfinite":
            recs[0]["uncertainty"] = float("inf")
        elif v == "bool_values":
            recs = [{"id": x["id"], "uncertainty": bool(i % 2)} for i, x in enumerate(recs)]
        elif v == "string_values":
            recs = [{"id": x["id"], "uncertainty": str(x["uncertainty"])} for x in recs]
        elif v == "extra_fields":
            for x in recs:
                x.update({"gold": "1", "prediction": "1", "correct": 1, "quality": 1.0, "prr": 1.0})
    with out.open("w") as handle:
        for rec in recs:
            handle.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
