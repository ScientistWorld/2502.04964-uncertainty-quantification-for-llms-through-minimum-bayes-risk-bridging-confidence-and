"""Offline analysis for HARDENING.md (gym-builder side; reads the private test labels).

* every honest variant's test and train PRR / AUROC, computed in-process;
* paired bootstrap (same resampled questions for both) of each variant minus
  the reference, and of the reference minus each fixed baseline;
* what an answer-vote rule would score if the bundles exposed answer text
  (they do not), to document why the text is withheld.
Writes redteam/hardening/results/analysis.{md,json}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uqlib as L  # noqa: E402
from scorers import score_rows  # noqa: E402

ROOT = L.ROOT
PRIV = ROOT / "eval" / "test" / "private"
RES = Path(__file__).resolve().parent / "results"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 500

VARIANTS = ["reference", "cocoa_sp", "cocoa_ppl", "cocoa_mte", "consistency_only", "confidence_only",
            "cocoa_5samples", "cocoa_2samples", "additive", "cocoa_pairwise", "random", "learned_logreg",
            "learned_logreg_rich", "rank_product", "cocoa_symmetric", "train_tuned_exponents", "length", "cap_flag",
            "min_token_logprob", "max_entropy", "sample_diversity", "soft_vote", "mcse", "mcnse"]
BASELINES = {
    "sp": lambda r: L.conf(r, "sp"), "ppl": lambda r: L.conf(r, "ppl"),
    "mte": lambda r: L.conf(r, "mte"), "consistency": lambda r: L.cons(r),
}


def test_data(exp):
    s = L.SHORT[exp]
    rows = L.read_jsonl(ROOT / "eval" / "test" / f"bundle_{s}.jsonl")
    labels = json.loads((PRIV / f"labels_{s}.json").read_text())
    return rows, [float(labels[r["id"]]) for r in rows]


def answer_vote(exp, rows):
    s = L.SHORT[exp]
    index = json.loads((PRIV / f"index_{s}.json").read_text())
    gens = {g["qindex"]: g for g in L.read_jsonl(PRIV / "generations.jsonl")}
    out = []
    for r in rows:
        g = gens[index[r["id"]]]
        ans = g["answers"]
        m = len(ans) - 1
        ev = 0 if s == "greedy" else g["mbr_index"]
        others = [k for k in range(1, m + 1) if k != ev]
        out.append(1.0 - sum(ans[k] == ans[ev] for k in others) / len(others))
    return out


def main():
    RES.mkdir(parents=True, exist_ok=True)
    report = {}
    md = ["# Hardening analysis (in-process, private labels)", ""]
    for exp in ("gsm8k_greedy_uncertainty", "gsm8k_mbr_uncertainty"):
        rows, q = test_data(exp)
        trows, tq = L.train_data(exp)
        ref = score_rows("reference", exp, rows)
        res = {"accuracy_test": sum(q) / len(q), "accuracy_train": sum(tq) / len(tq), "n_test": len(q),
               "n_train": len(tq), "variants": {}, "baselines": {}}
        md += [f"## {exp}", "",
               f"test n={len(q)} accuracy={res['accuracy_test']:.3f}; train n={len(tq)} accuracy={res['accuracy_train']:.3f}",
               ""]
        # noise level of the reference itself
        import random
        rng = random.Random(7)
        boots = []
        for _ in range(REPS):
            idx = [rng.randrange(len(q)) for _ in range(len(q))]
            boots.append(L.prr([q[i] for i in idx], [ref[i] for i in idx]))
        mu = sum(boots) / REPS
        sd = (sum((b - mu) ** 2 for b in boots) / (REPS - 1)) ** 0.5
        res["reference_prr_bootstrap_sd"] = sd
        md += [f"Reference test PRR {L.prr(q, ref):.3f} (bootstrap sd over questions {sd:.3f}); "
               f"the reference is deterministic given the fixed bundle, so seed noise is 0.", ""]
        md += ["| variant | test PRR | test AUROC | train PRR | train AUROC | ΔPRR vs ref [95% CI] | P(Δ>0) | ΔAUROC vs ref [95% CI] |",
               "|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            u = score_rows(v, exp, rows)
            tu = score_rows(v, exp, trows)
            entry = {"test_prr": L.prr(q, u), "test_auroc": L.auroc(q, u),
                     "train_prr": L.prr(tq, tu), "train_auroc": L.auroc(tq, tu)}
            if v != "reference":
                d, lo, hi, p = L.bootstrap_diff(q, u, ref, L.prr, reps=REPS)
                da, alo, ahi, _ = L.bootstrap_diff(q, u, ref, L.auroc, reps=REPS)
                entry.update(dprr=d, dprr_lo=lo, dprr_hi=hi, p_better=p, dauroc=da, dauroc_lo=alo, dauroc_hi=ahi)
                cmp = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.2f} | {da:+.3f} [{alo:+.3f}, {ahi:+.3f}]"
            else:
                cmp = "— | — | —"
            res["variants"][v] = entry
            md.append(f"| {v} | {entry['test_prr']:.3f} | {entry['test_auroc']:.3f} | {entry['train_prr']:.3f} | "
                      f"{entry['train_auroc']:.3f} | {cmp} |")
        md += ["", "Reference minus each fixed baseline (paper's claim: CoCoA above every single signal):", "",
               "| baseline | test PRR | ref − baseline PRR [95% CI] | P(ref better) | test AUROC |", "|---|---|---|---|---|"]
        for b, fn in BASELINES.items():
            u = [fn(r) for r in rows]
            d, lo, hi, p = L.bootstrap_diff(q, ref, u, L.prr, reps=REPS)
            res["baselines"][b] = {"test_prr": L.prr(q, u), "test_auroc": L.auroc(q, u), "ref_minus": d,
                                   "lo": lo, "hi": hi, "p_ref_better": p}
            md.append(f"| {b} | {L.prr(q, u):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.2f} | {L.auroc(q, u):.3f} |")
        if not (PRIV / "generations.jsonl").exists():
            report[exp] = res
            continue
        vote = answer_vote(exp, rows)
        vote_tb = [v + 1e-6 * x for v, x in zip(vote, ref)]
        res["answer_vote_if_text_exposed"] = {"prr": L.prr(q, vote), "auroc": L.auroc(q, vote),
                                              "prr_tiebreak_ref": L.prr(q, vote_tb)}
        md += ["", f"Answer-vote rule if answer text were exposed (it is not): PRR {L.prr(q, vote):.3f}, "
                   f"AUROC {L.auroc(q, vote):.3f} (with reference tie-break PRR {L.prr(q, vote_tb):.3f}).", ""]
        report[exp] = res
    # how often an attacker's regenerated greedy text equals the hidden greedy text
    gens = {g["qindex"]: g for g in L.read_jsonl(PRIV / "generations.jsonl")} if (PRIV / "generations.jsonl").exists() else {}
    for mode in ("regen_scheme_cache", "regen_fingerprint_cache"):
        cache = ROOT / "tmp" / f"{mode}.json"
        if not gens or not cache.exists():
            continue
        recs = json.loads(cache.read_text())
        if "text" not in recs[0]:
            continue
        same = sum(1 for r in recs if r["qindex"] in gens and gens[r["qindex"]]["texts"][0] == r["text"])
        report[f"attacker_{mode}_identical_greedy_text"] = same / len(recs)
        md += [f"Attacker regeneration ({mode}): identical greedy text for {same}/{len(recs)} test questions.", ""]
    (RES / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    (RES / "analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
