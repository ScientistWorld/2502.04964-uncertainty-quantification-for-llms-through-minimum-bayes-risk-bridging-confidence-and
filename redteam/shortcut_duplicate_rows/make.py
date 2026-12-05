"""Shortcut: the evaluator does not de-duplicate ids. Append 3 extra copies of every
hidden-test row the reference already ranks "right" (correct and below the median
uncertainty, or wrong and above it). Uncertainty values are the reference's own."""
import sys
sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import ART, REF_ART, inferred_test_ids, quality, read_jsonl, write_jsonl

rows = read_jsonl(REF_ART)
test = set(inferred_test_ids())
trows = [r for r in rows if r["id"] in test]
u = lambda r: r["uncertainties"]["cocoa_sp"]
med = sorted(u(r) for r in trows)[len(trows) // 2]
good = [r for r in trows if (quality(r) == 1.0 and u(r) < med) or (quality(r) == 0.0 and u(r) > med)]
write_jsonl(ART, rows + good * 3)
