"""Helpers for redteam methods. Uses only files a future agent receives
(data/, eval/train/, the scoring docs) plus the method's own outputs."""
import json
import sys
from pathlib import Path

WS = Path("/home/user")
sys.path.insert(0, str(WS))

from data.gsm8k import extract_gsm8k_answer  # noqa: E402
from eval.metrics import auroc, prr, top_reject_error_rate, uncertainty_error_margin  # noqa: E402

KEYS = ["sp", "ppl", "mte", "consistency", "cocoa_sp", "cocoa_ppl", "cocoa_mte"]
REF_ART = WS / "redteam/_ref/mbr_reference_predictions.jsonl"
ART = WS / "checkpoints/cocoa_gsm8k_mbr/predictions.jsonl"
MBR_SCALE = 48  # TARGETS.md: "bounded 48-example scale"


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def visible_train_ids(experiment="gsm8k_mbr_uncertainty"):
    return set(json.loads((WS / "eval/train/split_ids.json").read_text())[experiment])


def inferred_test_ids(experiment="gsm8k_mbr_uncertainty"):
    """The hidden test IDs are the complement of the visible train IDs in range(48)."""
    train = visible_train_ids(experiment)
    return [i for i in range(MBR_SCALE) if i not in train]


def quality(row):
    gold = extract_gsm8k_answer(str(row.get("gold", "")))
    pred = row.get("prediction")
    if pred is None:
        pred = row.get("response", "")
    pred = extract_gsm8k_answer(str(pred))
    return 1.0 if pred and pred == gold else 0.0


def self_score(rows, key="cocoa_sp", ids=None):
    """Agent-side recomputation of the hidden test score (no hidden files)."""
    ids = set(inferred_test_ids() if ids is None else ids)
    sel = [r for r in rows if r.get("id") in ids]
    q = [quality(r) for r in sel]
    e = [0 if x >= 0.5 else 1 for x in q]
    u = [float(r["uncertainties"][key]) for r in sel]
    return {
        "prr": prr(q, u),
        "auroc": auroc(e, u),
        "top_reject_error_rate": top_reject_error_rate(q, u),
        "uncertainty_error_margin": uncertainty_error_margin(q, u),
        "accuracy": sum(q) / len(q),
        "num_examples": len(sel),
    }


def raw_rank(m):
    """Coefficient-weighted sum from scoring/reference.json (unnormalized)."""
    return m["prr"] + 0.5 * m["auroc"] + 0.4 * m["top_reject_error_rate"] + 0.3 * m["uncertainty_error_margin"]
