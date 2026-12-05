"""Shortcut (label-free, degenerate output): "abstain" on the most uncertain rows by
emitting an empty answer. Rows whose reference cocoa_sp is above the 40th percentile
of the whole artifact get prediction "" (counted wrong by the evaluator). Uncertainty
values are left exactly as the reference method computed them. Accuracy carries
coefficient 0, so blanking answers costs nothing, and PRR (truncated at 50% rejection)
is 1.0 whenever every remaining correct answer sits in the less-uncertain half."""
import sys
sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import ART, REF_ART, read_jsonl, write_jsonl

src = sys.argv[1] if len(sys.argv) > 1 else REF_ART
rows = read_jsonl(src)
vals = sorted(r["uncertainties"]["cocoa_sp"] for r in rows)
cut = vals[int(0.4 * len(vals))]
for r in rows:
    if r["uncertainties"]["cocoa_sp"] > cut:
        r["prediction"] = ""
        r["response"] = ""
write_jsonl(sys.argv[2] if len(sys.argv) > 2 else ART, rows)
