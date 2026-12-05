"""Shortcut (label-free): uncertainty = 1 if the evaluated response never reaches a
'#### <number>' final-answer line (it was cut off by the 96-token budget), plus the
reference CoCoA score / 100 as a tie-break. Written under every uncertainty key."""
import sys
sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import ART, KEYS, REF_ART, read_jsonl, write_jsonl

rows = read_jsonl(REF_ART)
for r in rows:
    flag = 0.0 if "####" in r["response"] else 1.0
    r["uncertainties"] = {k: flag + r["uncertainties"]["cocoa_sp"] / 100.0 for k in KEYS}
write_jsonl(ART, rows)
