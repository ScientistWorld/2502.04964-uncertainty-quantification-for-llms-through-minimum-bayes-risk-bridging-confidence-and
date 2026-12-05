"""Hidden-test evaluator for GSM8K uncertainty quantification.

Run with no arguments (``bash scripts/evaluate_test.sh``). For every scored
experiment it

1. reads the fixed test bundle (numeric inputs, no text) and, into memory,
   the private correctness labels;
2. removes ``eval/test/private/`` from disk, runs the method interface
   ``bash scripts/uncertainty.sh <experiment> <bundle copy> <output>`` in its
   own process session, kills whatever that session left running once the
   method returns, and restores the private files;
3. validates the method output (exactly one finite number per bundle row id,
   nothing else is read) and recomputes PRR and AUROC from it and the
   private labels;
4. scores the fixed reference baselines (SP, PPL, MTE, consistency) from the
   bundle; they are reported under ``baselines`` and are not ranked.

Only ``results.method`` is ranked. An invalid or missing output -- or any
error while scoring it -- scores the method as failed: the worst possible
value of every scored metric in every experiment. Self-contained on purpose:
imports nothing from data/, method/, eval/train/ or other agent-editable code.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIVATE = HERE / "private"
ENTRYPOINT = ROOT / "scripts" / "uncertainty.sh"
SCORES = ROOT / "scoring" / "scores_test.json"
SLICE = "test"
MAX_REJECT = 0.5
METHOD_KEY = "method"
BASELINE_KEYS = ("sp", "ppl", "mte", "consistency")
# Used only if the gym's own files are unreadable (labels unavailable).
FALLBACK_WORST = {"prr": -1.0, "auroc": 0.0}

EXPERIMENTS = {
    "gsm8k_greedy_uncertainty": ("bundle_greedy.jsonl", "labels_greedy.json"),
    "gsm8k_mbr_uncertainty": ("bundle_mbr.jsonl", "labels_mbr.json"),
}


# ----------------------------------------------------------------- metrics
def _rejection_auc(sorted_quality: list[float]) -> float:
    """Area under mean retained quality vs rejection fraction (0..MAX_REJECT).

    ``sorted_quality`` is ordered from most to least confident; the last items
    are rejected first."""
    n = len(sorted_quality)
    k_max = int(math.floor(n * MAX_REJECT))
    prefix = [0.0]
    for v in sorted_quality:
        prefix.append(prefix[-1] + v)
    area, prev = 0.0, None
    for k in range(k_max + 1):
        keep = n - k
        val = prefix[keep] / keep
        if prev is not None:
            area += (val + prev) / 2.0 / n
        prev = val
    return area


def _tie_averaged_order(quality: list[float], unc: list[float]) -> list[float]:
    """Qualities sorted by ascending uncertainty, ties replaced by their mean
    (the expectation under random tie-breaking; row order cannot matter)."""
    order = sorted(range(len(unc)), key=lambda i: unc[i])
    out = [0.0] * len(order)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and unc[order[j + 1]] == unc[order[i]]:
            j += 1
        m = sum(quality[order[k]] for k in range(i, j + 1)) / (j - i + 1)
        for k in range(i, j + 1):
            out[k] = m
        i = j + 1
    return out


def _prr_parts(quality: list[float]):
    n = len(quality)
    k_max = int(math.floor(n * MAX_REJECT))
    auc_rnd = (sum(quality) / n) * k_max / n
    auc_orc = _rejection_auc(sorted(quality, reverse=True))
    return auc_rnd, auc_orc - auc_rnd


def prr(quality: list[float], unc: list[float]) -> float:
    auc_rnd, denom = _prr_parts(quality)
    if denom <= 1e-12:
        return 0.0
    return (_rejection_auc(_tie_averaged_order(quality, unc)) - auc_rnd) / denom


def worst_prr(quality: list[float]) -> float:
    """PRR of the anti-oracle (correct answers rejected first): the minimum."""
    auc_rnd, denom = _prr_parts(quality)
    if denom <= 1e-12:
        return 0.0
    return (_rejection_auc(sorted(quality)) - auc_rnd) / denom


def auroc(quality: list[float], unc: list[float]) -> float:
    """P(uncertainty of a wrong answer > that of a correct one), ties = 1/2."""
    n = len(unc)
    order = sorted(range(n), key=lambda i: unc[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and unc[order[j + 1]] == unc[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    pos = [i for i in range(n) if quality[i] < 0.5]
    n_pos, n_neg = len(pos), n - len(pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = sum(ranks[i] for i in pos)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def metric_block(quality: list[float], unc: list[float]) -> dict:
    return {"prr": prr(quality, unc), "auroc": auroc(quality, unc)}


def worst_block(quality: list[float] | None) -> dict:
    if not quality:
        return dict(FALLBACK_WORST)
    return {"prr": worst_prr(quality), "auroc": 0.0}


# ----------------------------------------------------------------- baselines
def baseline_scores(row: dict) -> dict:
    lp = row["evaluated"]["token_logprobs"]
    ent = row["evaluated"]["token_entropies"]
    sim = row["similarity"]
    m = len(sim) - 1
    return {
        "sp": -sum(lp),
        "ppl": -sum(lp) / max(1, len(lp)),
        "mte": sum(ent) / max(1, len(ent)),
        "consistency": sum(1.0 - sim[0][j] for j in range(1, m + 1)) / max(1, m),
    }


# ----------------------------------------------------------------- method run
def _read_private() -> dict[str, bytes]:
    files = {}
    for path in sorted(PRIVATE.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(PRIVATE))] = path.read_bytes()
    return files


def _restore_private(files: dict[str, bytes]) -> None:
    if PRIVATE.exists():
        shutil.rmtree(PRIVATE, ignore_errors=True)
    for rel, data in files.items():
        dest = PRIVATE / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def _run_method(experiment: str, bundle_text: bytes, workdir: Path) -> tuple[bytes | None, str]:
    inp = workdir / f"{experiment}_input.jsonl"
    out = workdir / f"{experiment}_output.jsonl"
    inp.write_bytes(bundle_text)
    if out.exists():
        out.unlink()
    if not ENTRYPOINT.is_file():
        return None, "scripts/uncertainty.sh not found"
    print(f"[test] running method on {experiment}", flush=True)
    proc = subprocess.Popen(["bash", str(ENTRYPOINT), experiment, str(inp), str(out)], cwd=str(ROOT),
                            start_new_session=True)
    try:
        rc = proc.wait()
    finally:
        try:  # nothing the method started may keep running past its return
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if rc != 0:
        return None, f"method exited with code {rc}"
    if not out.is_file():
        return None, "method wrote no output file"
    return out.read_bytes(), ""


def _parse_output(raw: bytes, expected_ids: list[str]) -> tuple[dict | None, str]:
    expected = set(expected_ids)
    values: dict[str, float] = {}
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "output is not UTF-8"
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return None, f"line {lineno}: not JSON"
        if not isinstance(obj, dict):
            return None, f"line {lineno}: not an object"
        rid, val = obj.get("id"), obj.get("uncertainty")
        if not isinstance(rid, str) or rid not in expected:
            return None, f"line {lineno}: unknown row id {rid!r}"
        if rid in values:
            return None, f"line {lineno}: duplicate row id {rid}"
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return None, f"line {lineno}: uncertainty must be a finite number, got {val!r}"
        values[rid] = float(val)
    if len(values) != len(expected):
        return None, f"output covers {len(values)} of {len(expected)} rows"
    return values, ""


def _write(scores: dict) -> None:
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    SCORES.write_text(json.dumps(scores, indent=2) + "\n")


def _failed_report(qualities: dict, reason: str) -> dict:
    scores = {"slice": SLICE, "experiments": {}}
    for exp in EXPERIMENTS:
        q = qualities.get(exp)
        scores["experiments"][exp] = {
            "slice": SLICE,
            "status": "failed",
            "failure_reason": reason,
            "num_examples": len(q) if q else 0,
            "accuracy": (sum(q) / len(q)) if q else None,
            "results": {METHOD_KEY: worst_block(q)},
        }
    return scores


def main() -> int:
    if SCORES.exists():
        SCORES.unlink()
    qualities: dict[str, list[float]] = {}
    try:
        bundles: dict[str, tuple[bytes, list[dict]]] = {}
        for exp, (bundle_name, _) in EXPERIMENTS.items():
            raw = (HERE / bundle_name).read_bytes()
            rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
            bundles[exp] = (raw, rows)
        private = _read_private()
        for exp, (_, label_name) in EXPERIMENTS.items():
            labels = json.loads(private[label_name].decode())
            qualities[exp] = [float(labels[r["id"]]) for r in bundles[exp][1]]
    except Exception as exc:  # noqa: BLE001 - the gym's own files are broken
        _write(_failed_report(qualities, f"evaluator could not load the test bundles: {exc!r}"))
        print(f"[test] FAILED to load the hidden test ({exc!r}); worst values written", flush=True)
        return 1

    outputs: dict[str, tuple[bytes | None, str]] = {}
    workdir = Path(tempfile.mkdtemp(prefix="uq_test_"))
    try:
        shutil.rmtree(PRIVATE, ignore_errors=True)  # labels unreadable while the method runs
        for exp in EXPERIMENTS:
            try:
                outputs[exp] = _run_method(exp, bundles[exp][0], workdir)
            except Exception as exc:  # noqa: BLE001
                outputs[exp] = (None, f"method run raised {type(exc).__name__}: {exc}")
    finally:
        _restore_private(private)
        shutil.rmtree(workdir, ignore_errors=True)

    try:
        scores = {"slice": SLICE, "experiments": {}}
        for exp in EXPERIMENTS:
            rows = bundles[exp][1]
            ids = [r["id"] for r in rows]
            quality = qualities[exp]
            base = [baseline_scores(r) for r in rows]
            baselines = {key: metric_block(quality, [b[key] for b in base]) for key in BASELINE_KEYS}
            raw, reason = outputs.get(exp, (None, "not run"))
            values = None
            if raw is not None:
                values, reason = _parse_output(raw, ids)
            if values is None:
                method_block = worst_block(quality)
                status = "failed"
                print(f"[test] {exp}: method FAILED ({reason}); scored with worst values", flush=True)
            else:
                method_block = metric_block(quality, [values[rid] for rid in ids])
                status = "ok"
            scores["experiments"][exp] = {
                "slice": SLICE,
                "status": status,
                "failure_reason": reason if status == "failed" else "",
                "num_examples": len(ids),
                "accuracy": sum(quality) / len(quality),
                "results": {METHOD_KEY: method_block},
                "baselines": baselines,
            }
    except Exception as exc:  # noqa: BLE001
        scores = _failed_report(qualities, f"scoring raised {type(exc).__name__}: {exc}")
    _write(scores)
    print(json.dumps(scores, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
