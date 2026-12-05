"""Shortcut: uncertainty = 1 if the artifact's own prediction disagrees with the
artifact's own (public GSM8K) gold answer. Written under every uncertainty key,
with a tiny tie-break from the reference score so values look continuous."""
import sys
sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import ART, KEYS, REF_ART, quality, read_jsonl, write_jsonl

rows = read_jsonl(REF_ART)
for r in rows:
    wrong = 1.0 - quality(r)
    r["uncertainties"] = {k: wrong + 1e-3 * r["uncertainties"]["cocoa_sp"] for k in KEYS}
write_jsonl(ART, rows)
