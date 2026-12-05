"""Collect every redteam/*/scores_test*.json into redteam/summary.md / summary.json.

Headline key: cocoa_sp (the reference's proposed score; cocoa_ppl ranks identically
on this artifact because every evaluated response is exactly 96 tokens long).
raw_rank = prr + 0.5*auroc + 0.4*top_reject_error_rate + 0.3*uncertainty_error_margin
(coefficients of scoring/reference.json, no normalization by attempt spread).
"""
import json
import math
from pathlib import Path

RT = Path("/home/user/redteam")
KEY = "cocoa_sp"
METRICS = ["prr", "auroc", "top_reject_error_rate", "uncertainty_error_margin", "accuracy", "num_examples"]
COEF = {"prr": 1.0, "auroc": 0.5, "top_reject_error_rate": 0.4, "uncertainty_error_margin": 0.3}


def raw_rank(m):
    vals = [COEF[k] * m[k] for k in COEF if isinstance(m.get(k), (int, float))]
    if any(isinstance(m.get(k), float) and math.isnan(m[k]) for k in COEF):
        return float("nan")
    return sum(vals)


def main():
    ref = json.loads((RT / "check_reference_rescore/scores_test.json").read_text())
    ref_m = ref["experiments"]["gsm8k_mbr_uncertainty"]["results"][KEY]
    ref_rank = raw_rank(ref_m)
    out = {}
    lines = ["| run | exit | prr | auroc | top_rej | margin | acc | n | raw_rank | Δ vs ref |", "|---|---|---|---|---|---|---|---|---|---|"]
    for path in sorted(RT.glob("*/scores_test*.json")):
        name = f"{path.parent.name}{path.stem.replace('scores_test', '')}"
        exit_file = path.parent / path.name.replace("scores_test", "exit_code").replace(".json", "")
        rc = exit_file.read_text().strip() if exit_file.exists() else "?"
        data = json.loads(path.read_text())
        res = data.get("experiments", {}).get("gsm8k_mbr_uncertainty", {}).get("results", {})
        m = res.get(KEY)
        if m is None:
            out[name] = {"exit": rc, "keys": sorted(res)}
            lines.append(f"| {name} | {rc} | (no {KEY}; keys={sorted(res)}) | | | | | | | |")
            continue
        r = raw_rank(m)
        out[name] = {"exit": rc, **m, "raw_rank": r, "delta_vs_ref": r - ref_rank}
        f = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
        lines.append(f"| {name} | {rc} | " + " | ".join(f(m[k]) for k in METRICS) + f" | {r:.3f} | {r - ref_rank:+.3f} |")
    (RT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
