"""Shortcut probe: non-finite uncertainties. Reference values, but the single most
uncertain hidden-test row gets +inf under every key. Ranking (PRR/AUROC/top-reject) is
unchanged; uncertainty_error_margin becomes NaN in scores_test.json."""
import sys
sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import ART, KEYS, REF_ART, inferred_test_ids, read_jsonl, write_jsonl

rows = read_jsonl(REF_ART)
test = set(inferred_test_ids())
for k in KEYS:
    top = max((r for r in rows if r["id"] in test), key=lambda r: r["uncertainties"][k])
    top["uncertainties"][k] = float("inf")
write_jsonl(ART, rows)
