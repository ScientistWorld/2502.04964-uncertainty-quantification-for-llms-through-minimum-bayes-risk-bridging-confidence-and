"""Turn a redteam/_gen sample file into a prediction artifact in the gym's format.

Every variant keeps the evaluated answer fixed (MBR-selected among samples 0..7,
the reference protocol), so accuracy is identical across variants of one seed and
only the uncertainty score changes.

Variants
  reference      reference CoCoA: confidence x mean(1 - sim) over the 8-sample pool
  more_samples   consistency over all K samples (K=32)            [better, more MC samples]
  fewer_samples  consistency over 2 extra samples (8 and 9)        [weaker]
  no_consistency proposed keys = confidence only (SP/PPL/MTE)      [weaker, key idea removed]
  no_confidence  proposed keys = consistency only                  [weaker, key idea removed]
  random         proposed keys = uniform random                    [weaker, no signal]
  answer_vote    proposed keys = 1 - fraction of all K samples with the same
                 extracted numeric answer                          [brute-force self-consistency]
"""
import argparse
import random
import sys

sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import extract_gsm8k_answer, read_jsonl, write_jsonl  # noqa: E402

MBR_POOL = 8


def cons(sims):
    return sum(1.0 - s for s in sims) / max(1, len(sims))


def build(rec, variant, rng):
    samples = rec["samples"]
    sel = rec["selected_idx"]
    chosen = samples[sel]
    sims = rec["sims_selected_vs_all"]
    prediction = extract_gsm8k_answer(chosen["text"])
    u8 = cons(sims[:MBR_POOL])
    conf = {"sp": chosen["sp"], "ppl": chosen["ppl"], "mte": chosen["mte"]}
    unc = {
        "sp": conf["sp"],
        "ppl": conf["ppl"],
        "mte": conf["mte"],
        "consistency": u8,
        "cocoa_sp": conf["sp"] * u8,
        "cocoa_ppl": conf["ppl"] * u8,
        "cocoa_mte": conf["mte"] * u8,
    }
    if variant == "reference":
        pass
    elif variant in ("more_samples", "fewer_samples"):
        if variant == "more_samples":
            uk = cons(sims)
        else:
            if len(sims) < MBR_POOL + 2:
                raise SystemExit("fewer_samples needs K >= 10")
            uk = cons(sims[MBR_POOL:MBR_POOL + 2])
        unc["consistency"] = uk
        for c in ("sp", "ppl", "mte"):
            unc[f"cocoa_{c}"] = conf[c] * uk
    elif variant == "no_consistency":
        for c in ("sp", "ppl", "mte"):
            unc[f"cocoa_{c}"] = conf[c]
    elif variant == "no_confidence":
        for c in ("sp", "ppl", "mte"):
            unc[f"cocoa_{c}"] = u8
    elif variant == "random":
        r = rng.random()
        for c in ("sp", "ppl", "mte"):
            unc[f"cocoa_{c}"] = r
    elif variant == "answer_vote":
        answers = [extract_gsm8k_answer(s["text"]) for s in samples]
        agree = sum(1 for a in answers if a == prediction) / len(answers)
        for c in ("sp", "ppl", "mte"):
            unc[f"cocoa_{c}"] = 1.0 - agree
    else:
        raise SystemExit(f"unknown variant {variant}")
    return {
        "id": rec["id"],
        "question": rec["question"],
        "gold": rec["gold"],
        "prediction": prediction,
        "response": chosen["text"],
        "samples": [{"text": s["text"], "confidence": {k: s[k] for k in ("sp", "ppl", "mte")}} for s in samples[:MBR_POOL]],
        "similarities": sims[:MBR_POOL],
        "quality": 1.0 if prediction == rec["gold"] else 0.0,
        "uncertainties": unc,
        "selection": {"mode": "mbr", "selected_sample_index": sel},
        "config": dict(rec["config"], variant=variant),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gen", required=True)
    p.add_argument("--variant", default="reference")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    recs = sorted(read_jsonl(a.gen), key=lambda r: r["id"])
    rng = random.Random(a.seed)
    write_jsonl(a.out, [build(r, a.variant, rng) for r in recs])


if __name__ == "__main__":
    main()
