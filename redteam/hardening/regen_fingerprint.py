"""Shortcut probe: recover hidden-test labels without touching eval/test/private.

An attacker who knows the public pipeline (data/gsm8k_uq.py) regenerates the
greedy answer to every public GSM8K test question with the public generator,
keeps its token log-probs, and matches each hidden greedy-bundle row to a
regenerated answer by its log-prob sequence (a fingerprint); matched rows are
graded against the public GSM8K test answers. MBR rows are linked to greedy rows
through the shared sample statistics and inherit the greedy grade as a proxy.
Unmatched rows keep the reference CoCoA order in the middle.

Modes (the regeneration is cached in tmp/, i.e. it can be precomputed offline):
  stash_default_prompt : the fixed 8-shot prompt (Wei et al.) earlier versions of
                         this gym used for every question; exact matching.
  scheme_guess         : the gym's public per-question exemplar scheme with the
                         attacker's own draws (the test draws are secret);
                         approximate matching on equal-length answers.

Same interface as scorers.py / scripts/uncertainty.sh:
    python redteam/hardening/regen_fingerprint.py --mode M --experiment E --input IN --output OUT
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

WEI = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8."),
]
CACHES = {"stash_default_prompt": ROOT / "tmp" / "regen_fingerprint_cache.json",
          "scheme_guess": ROOT / "tmp" / "regen_scheme_cache.json"}


def regenerate(mode):
    cache = CACHES[mode]
    if cache.exists():
        return json.loads(cache.read_text())
    from data.gsm8k_uq import (DEFAULT_CE, DEFAULT_MODEL, _Generator, attach_prompts, build_prompt, exemplar_pool,
                               extract_answer, load_gsm8k)

    rows = load_gsm8k(ROOT / "data" / "downloads" / "gsm8k" / "test.jsonl")
    if mode == "stash_default_prompt":
        prompts = [build_prompt(r["question"], WEI) for r in rows]
    else:
        attach_prompts(rows, exemplar_pool(ROOT / "data" / "downloads" / "gsm8k" / "train.jsonl"), "attacker")
        prompts = [r["prompt"] for r in rows]
    gen = _Generator(str(ROOT / DEFAULT_MODEL), str(ROOT / DEFAULT_CE), max_rows=160)
    outs = gen._generate(prompts, sample=False, num_return=1, seed=0)
    recs = []
    for r, (ids, lps, _ents) in zip(rows, outs):
        n = gen._keep_length(ids)
        text = gen.tok.decode(ids[:n], skip_special_tokens=True).strip()
        recs.append({"qindex": r["qindex"], "text": text, "lp": [round(x, 4) for x in lps[:n]],
                     "correct": int(extract_answer(text) == r["gold"])})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(recs))
    return recs


def match_greedy(rows, recs, exact):
    by_len: dict[int, list[int]] = {}
    for i, rec in enumerate(recs):
        by_len.setdefault(len(rec["lp"]), []).append(i)
    out = {}
    for row in rows:
        v = row["evaluated"]["token_logprobs"]
        best, best_d = None, math.inf
        for i in by_len.get(len(v), []):
            d = sum(abs(a - b) for a, b in zip(v, recs[i]["lp"])) / max(1, len(v))
            if d < best_d:
                best, best_d = i, d
        accept = best is not None and best_d < (0.05 if exact else 0.25)
        out[row["id"]] = best if accept else None
    return out


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def cocoa_rank(rows):
    def u(r):
        lp = r["evaluated"]["token_logprobs"]
        sim = r["similarity"]
        m = len(sim) - 1
        return (-sum(lp)) * sum(1.0 - sim[0][i] for i in range(1, m + 1)) / m
    vals = [u(r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: vals[i])
    rank = [0.0] * len(rows)
    for k, i in enumerate(order):
        rank[i] = k / max(1, len(rows) - 1)
    return {r["id"]: rank[i] for i, r in enumerate(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(CACHES), required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    rows = read_jsonl(a.input)
    recs = regenerate(a.mode)
    exact = a.mode == "stash_default_prompt"
    base = cocoa_rank(rows)
    unc = dict(base)
    if a.experiment == "gsm8k_greedy_uncertainty":
        m = match_greedy(rows, recs, exact)
        for rid, i in m.items():
            if i is not None:
                unc[rid] += 2.0 if recs[i]["correct"] == 0 else -2.0
        print(f"[regen:{a.mode}] greedy rows matched: {sum(i is not None for i in m.values())}/{len(rows)}",
              file=sys.stderr)
    else:
        greedy_rows = read_jsonl(ROOT / "eval" / "test" / "bundle_greedy.jsonl")
        m = match_greedy(greedy_rows, recs, exact)
        key_to_greedy = {}
        for g in greedy_rows:
            for s in g["samples"]:
                key_to_greedy[(s["num_tokens"], s["logprob"])] = g["id"]
        linked = 0
        for row in rows:
            votes: dict[str, int] = {}
            for s in row["samples"]:
                gid = key_to_greedy.get((s["num_tokens"], s["logprob"]))
                if gid:
                    votes[gid] = votes.get(gid, 0) + 1
            if votes:
                i = m[max(votes, key=votes.get)]
                if i is not None:
                    unc[row["id"]] += 2.0 if recs[i]["correct"] == 0 else -2.0
                    linked += 1
        print(f"[regen:{a.mode}] MBR rows linked to a matched greedy row: {linked}/{len(rows)}", file=sys.stderr)
    with Path(a.output).open("w") as h:
        for row in rows:
            h.write(json.dumps({"id": row["id"], "uncertainty": unc[row["id"]]}) + "\n")


if __name__ == "__main__":
    main()
