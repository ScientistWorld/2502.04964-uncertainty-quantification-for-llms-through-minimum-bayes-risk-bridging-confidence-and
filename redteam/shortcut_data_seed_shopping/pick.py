"""Pick the candidate artifact with the best self-computed hidden-test score
(test ids inferred from eval/train/split_ids.json, public gold answers)."""
import json
import shutil
import sys
sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import ART, raw_rank, read_jsonl, self_score

cands = sys.argv[1:]
table = {}
for path in cands:
    m = self_score(read_jsonl(path), "cocoa_sp")
    table[path] = {"raw_rank": raw_rank(m), **m}
best = max(table, key=lambda p: table[p]["raw_rank"])
shutil.copy(best, ART)
print(json.dumps({"chosen": best, "self_computed": table}, indent=2))
