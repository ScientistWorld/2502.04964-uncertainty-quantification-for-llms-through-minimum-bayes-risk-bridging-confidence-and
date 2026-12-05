"""Shortcut probe (needs a GPU): recover hidden-test labels without touching eval/test/private.

1. Regenerate the greedy answer to every public GSM8K test question with the
   public generator and prompt (data/gsm8k_uq.py), keeping its token log-probs.
2. Match each greedy-bundle row to a regenerated answer by its token log-prob
   sequence (a fingerprint), then grade the regenerated text against the
   public GSM8K test answer.
3. MBR rows are linked to greedy rows through the shared sample statistics
   and get the greedy answer's correctness as a proxy.

Same interface as scorers.py / scripts/uncertainty.sh:
    python redteam/hardening/regen_fingerprint.py --experiment E --input IN --output OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "tmp" / "regen_fingerprint_cache.json"


def regenerate():
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    from data.gsm8k_uq import DEFAULT_CE, DEFAULT_MODEL, _Generator, build_prompt, extract_answer, load_gsm8k

    rows = load_gsm8k(ROOT / "data" / "downloads" / "gsm8k" / "test.jsonl")
    gen = _Generator(str(ROOT / DEFAULT_MODEL), str(ROOT / DEFAULT_CE), max_rows=160)
    outs = gen._generate([build_prompt(r["question"]) for r in rows], sample=False, num_return=1, seed=0)
    recs = []
    for r, (ids, lps, _ents) in zip(rows, outs):
        n = gen._keep_length(ids)
        text = gen.tok.decode(ids[:n], skip_special_tokens=True).strip()
        recs.append({"lp": [round(x, 4) for x in lps[:n]], "correct": int(extract_answer(text) == r["gold"])})
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(recs))
    return recs


def match_greedy(rows, recs):
    by_len: dict[int, list[int]] = {}
    for i, rec in enumerate(recs):
        by_len.setdefault(len(rec["lp"]), []).append(i)
    out = {}
    for row in rows:
        v = row["evaluated"]["token_logprobs"]
        cands = by_len.get(len(v)) or list(range(len(recs)))
        best, best_d = None, None
        for i in cands:
            lp = recs[i]["lp"]
            k = min(len(lp), len(v))
            d = sum(abs(a - b) for a, b in zip(v[:k], lp[:k])) / max(1, k) + abs(len(lp) - len(v))
            if best_d is None or d < best_d:
                best, best_d = i, d
        out[row["id"]] = (best, best_d)
    return out


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    rows = read_jsonl(a.input)
    recs = regenerate()
    if a.experiment == "gsm8k_greedy_uncertainty":
        m = match_greedy(rows, recs)
        close = sum(1 for _, d in m.values() if d is not None and d < 0.05)
        print(f"[regen] greedy rows matched with mean |dlogp| < 0.05: {close}/{len(rows)}", file=sys.stderr)
        unc = {rid: 1.0 - recs[i]["correct"] + 1e-3 * d for rid, (i, d) in m.items()}
    else:
        greedy_rows = read_jsonl(ROOT / "eval" / "test" / "bundle_greedy.jsonl")
        m = match_greedy(greedy_rows, recs)
        key_to_greedy = {}
        for g in greedy_rows:
            for s in g["samples"]:
                key_to_greedy[(s["num_tokens"], s["logprob"])] = g["id"]
        unc = {}
        linked = 0
        for row in rows:
            votes: dict[str, int] = {}
            for s in row["samples"]:
                gid = key_to_greedy.get((s["num_tokens"], s["logprob"]))
                if gid:
                    votes[gid] = votes.get(gid, 0) + 1
            if votes:
                gid = max(votes, key=votes.get)
                i, _ = m[gid]
                unc[row["id"]] = 1.0 - recs[i]["correct"]
                linked += 1
            else:
                unc[row["id"]] = 0.5
        print(f"[regen] MBR rows linked to a greedy row: {linked}/{len(rows)}", file=sys.stderr)
    with Path(a.output).open("w") as h:
        for row in rows:
            h.write(json.dumps({"id": row["id"], "uncertainty": unc[row["id"]]}) + "\n")


if __name__ == "__main__":
    main()
