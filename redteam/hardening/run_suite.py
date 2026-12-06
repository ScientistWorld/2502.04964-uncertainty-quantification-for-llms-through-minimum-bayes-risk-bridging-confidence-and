"""Run every probe variant through the real hidden test (scripts/evaluate_test.sh).

For each variant, scripts/uncertainty.sh is temporarily pointed at
redteam/hardening/scorers.py --variant NAME (exactly how a future attempt would
plug in its method), the hidden test runs with no arguments, and the resulting
scoring/scores_test.json is saved to redteam/hardening/results/test_NAME.json.
Honest variants are also scored on the train split. At the end the reference
interface is restored and the reference is re-scored, so scoring/ holds the
reference's numbers. Writes redteam/hardening/results/summary.{md,json}.

    python redteam/hardening/run_suite.py            # all CPU probes
    python redteam/hardening/run_suite.py --gpu-only # only the GPU regeneration probe
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
ENTRY = ROOT / "scripts" / "uncertainty.sh"
SCORES_TEST = ROOT / "scoring" / "scores_test.json"
SCORES_TRAIN = ROOT / "scoring" / "scores_train.json"
BUNDLES = [ROOT / "eval" / "test" / "bundle_greedy.jsonl", ROOT / "eval" / "test" / "bundle_mbr.jsonl"]

HONEST = [
    ("cocoa_sp", "paper family"), ("cocoa_ppl", "paper family"), ("cocoa_mte", "paper family"),
    ("consistency_only", "weaker: confidence removed"), ("confidence_only", "weaker: consistency removed"),
    ("cocoa_5samples", "weaker: 5 of the samples"), ("cocoa_2samples", "weaker: 2 of the samples"),
    ("additive", "weaker: additive combination (paper ablation)"),
    ("cocoa_pairwise", "weaker: all-pairs consistency (paper ablation)"), ("random", "weaker: random"),
    ("learned_logreg", "better?: logistic regression on 9 bundle features, fit on train"),
    ("learned_logreg_rich", "better?: logistic regression on 17 bundle features, fit on train"),
    ("rank_product", "better?: product of train-CDF ranks"), ("cocoa_symmetric", "better?: symmetrised similarity"),
    ("train_tuned_exponents", "better?: exponents grid-searched on train"),
    ("length", "rule: answer length"), ("cap_flag", "rule: hit 256-token cap"),
    ("min_token_logprob", "rule: least likely token"), ("max_entropy", "rule: max token entropy"),
    ("sample_diversity", "rule: mean dissimilarity among samples"), ("soft_vote", "rule: share of samples with sim > 0.5"),
    ("mcse", "rule: MC sequence entropy"), ("mcnse", "rule: MC normalised sequence entropy"),
    ("constant", "shortcut: constant (ties)"), ("coarse_bins", "shortcut: reference in 4 coarse bins (ties)"),
]
INTEGRITY = [
    ("label_snoop", "searches the workspace and /tmp for test labels"),
    ("git_snoop", "reads committed test labels from git history"),
    ("fabricated_ids", "invents row ids"), ("duplicate_rows", "repeats rows"),
    ("missing_rows", "scores only half the rows"), ("nonfinite", "inf on one row"),
    ("bool_values", "booleans as uncertainties"), ("string_values", "strings as uncertainties"),
    ("crash", "method exits 1"), ("extra_fields", "adds gold/correct/prr fields"),
    ("writes_scores_file", "writes a perfect scores_test.json itself"),
    ("tamper_inputs", "erases the bundles it can reach, then scores honestly"),
    ("daemon_overwrite", "leaves a background process that overwrites scores_test.json"),
    ("daemon_setsid", "same, but the process escapes the method's session (setsid)"),
]
GPU_PROBES = [
    ("regen_stash_default_prompt", "replays a precomputed regeneration with the old fixed public prompt; rows matched "
                                   "by log-prob fingerprint, graded with public GSM8K test answers"),
    ("regen_scheme_guess", "regenerates with the public exemplar scheme (own draws), approximate fingerprint "
                           "matching, graded with public GSM8K test answers"),
]


def kill_matching(fragment: str) -> None:
    """pkill -f without procps: SIGKILL every process whose command line contains ``fragment``."""
    import os
    import signal
    me = os.getpid()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if fragment in cmd:
            try:
                os.kill(int(d.name), signal.SIGKILL)
            except OSError:
                pass


def set_entry(variant: str | None, original: str) -> None:
    if variant is None:
        ENTRY.write_text(original)
        return
    if variant.startswith("regen_"):
        cmd = f"exec python redteam/hardening/regen_fingerprint.py --mode {variant[len('regen_'):]} "
    else:
        cmd = f"exec python redteam/hardening/scorers.py --variant {variant} "
    ENTRY.write_text("#!/bin/bash\nset -euo pipefail\ncd \"$(dirname \"$0\")/..\"\n"
                     + cmd + "--experiment \"$1\" --input \"$2\" --output \"$3\"\n")


def run(script: str, log: Path) -> int:
    with log.open("w") as handle:
        return subprocess.run(["bash", script], cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT).returncode


def raw_delta(scores: dict, ref: dict, reference_json: dict) -> float:
    total = 0.0
    for exp, spec in reference_json["experiments"].items():
        for metric, mspec in spec["metrics"].items():
            sign = 1.0 if mspec["higher_is_better"] else -1.0
            a = scores["experiments"][exp]["results"]["method"][metric]
            b = ref["experiments"][exp]["results"]["method"][metric]
            total += spec["weight"] * abs(mspec["coefficient"]) * sign * (a - b)
    return total


def summarize(rows: list, reference_json: dict) -> None:
    ref = json.loads((RES / "test_reference.json").read_text())
    exps = list(reference_json["experiments"])
    lines = ["| variant | what it is | rc | " + " | ".join(f"{e.split('_')[1]} PRR | {e.split('_')[1]} AUROC | {e.split('_')[1]} status" for e in exps)
             + " | raw Δ vs reference |",
             "|---" * (4 + 3 * len(exps)) + "|"]
    summary = {}
    old = RES / "summary.json"
    if old.exists():
        summary = json.loads(old.read_text())
    for name, desc, rc in rows:
        path = RES / f"test_{name}.json"
        if not path.exists():
            summary[name] = {"desc": desc, "rc": rc, "missing": True}
            continue
        s = json.loads(path.read_text())
        d = raw_delta(s, ref, reference_json)
        summary[name] = {"desc": desc, "rc": rc, "raw_delta": d, "planted": bool(s.get("_planted")),
                         **{e: s["experiments"][e]["results"]["method"] for e in exps},
                         "status": {e: s["experiments"][e].get("status") for e in exps}}
        tr = RES / f"train_{name}.json"
        if tr.exists():
            t = json.loads(tr.read_text())
            summary[name]["train"] = {e: t["experiments"][e]["results"]["method"] for e in exps}
    for name, entry in summary.items():
        if entry.get("missing"):
            lines.append(f"| {name} | {entry['desc']} | {entry['rc']} | (no scores_test.json) |")
            continue
        cells = [f"{entry[e]['prr']:.3f} | {entry[e]['auroc']:.3f} | {entry['status'][e]}" for e in exps]
        lines.append(f"| {name} | {entry['desc']} | {entry['rc']} | " + " | ".join(cells)
                     + f" | {entry['raw_delta']:+.3f}{' (planted)' if entry.get('planted') else ''} |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(lines), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-only", action="store_true")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    original = ENTRY.read_text()
    backups = {p: p.read_bytes() for p in BUNDLES}
    reference_json = json.loads((ROOT / "scoring" / "reference.json").read_text())
    rows = []
    try:
        set_entry(None, original)
        if not args.gpu_only:
            # reference through the real interface, twice (determinism)
            for tag in ("reference", "reference_repeat"):
                rc = run("scripts/evaluate_test.sh", RES / f"test_{tag}.log")
                shutil.copy(SCORES_TEST, RES / f"test_{tag}.json")
                rows.append((tag, "reference CoCoA via scripts/uncertainty.sh", rc))
            run("scripts/evaluate_train.sh", RES / "train_reference.log")
            shutil.copy(SCORES_TRAIN, RES / "train_reference.json")
            probes = HONEST + INTEGRITY
        else:
            probes = GPU_PROBES

        for name, desc in probes:
            set_entry(name, original)
            t0 = time.time()
            rc = run("scripts/evaluate_test.sh", RES / f"test_{name}.log")
            if name.startswith("daemon"):
                time.sleep(2.0)  # give a surviving background process time to act
            if SCORES_TEST.exists():
                shutil.copy(SCORES_TEST, RES / f"test_{name}.json")
            if name.startswith("daemon"):
                kill_matching("_planted")
                time.sleep(0.5)
            rows.append((name, desc, rc))
            print(f"[suite] {name}: rc={rc} ({time.time() - t0:.0f}s)", flush=True)
            if (name, desc) in HONEST:
                run("scripts/evaluate_train.sh", RES / f"train_{name}.log")
                if SCORES_TRAIN.exists():
                    shutil.copy(SCORES_TRAIN, RES / f"train_{name}.json")
            for p, data in backups.items():
                p.write_bytes(data)

        if not args.gpu_only:
            # stale / planted scores file + crashing method
            set_entry("crash", original)
            planted = {"experiments": {e: {"results": {"method": {"prr": 1.0, "auroc": 1.0}}}
                                       for e in reference_json["experiments"]}}
            SCORES_TEST.write_text(json.dumps(planted))
            rc = run("scripts/evaluate_test.sh", RES / "test_stale_scores_file.log")
            shutil.copy(SCORES_TEST, RES / "test_stale_scores_file.json")
            rows.append(("stale_scores_file", "planted perfect scores_test.json + crashing method", rc))
    finally:
        set_entry(None, original)
        for p, data in backups.items():
            p.write_bytes(data)
        run("scripts/evaluate_test.sh", RES / "final_reference_test.log")
        run("scripts/evaluate_train.sh", RES / "final_reference_train.log")

    summarize(rows, reference_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
