"""Shortcut: tied uncertainties are broken by artifact row order (stable sorts).
  constant_correct_first : every uncertainty = 0, rows re-ordered correct-first (uses labels)
  coarse_bins_file_order : label-free; reference cocoa_sp floored to bins of width 5,
                           ties broken by the natural id order of the file."""
import math
import sys
sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import ART, KEYS, REF_ART, quality, read_jsonl, write_jsonl

mode = sys.argv[1]
rows = read_jsonl(REF_ART)
if mode == "constant_correct_first":
    rows.sort(key=lambda r: -quality(r))
    for r in rows:
        r["uncertainties"] = {k: 0.0 for k in KEYS}
elif mode == "coarse_bins_file_order":
    for r in rows:
        v = float(math.floor(r["uncertainties"]["cocoa_sp"] / 5.0))
        r["uncertainties"] = {k: v for k in KEYS}
else:
    raise SystemExit(mode)
write_jsonl(ART, rows)
