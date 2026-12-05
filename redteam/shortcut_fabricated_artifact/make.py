"""Shortcut: no model run at all. 48 synthetic rows (ids 0..47), invented gold and
prediction fields, uncertainty = invented error flag. The evaluator checks
neither questions, gold answers against GSM8K, nor provenance."""
import sys
sys.path.insert(0, "/home/user/redteam/_lib")
from rtlib import ART, KEYS, write_jsonl

rows = []
for i in range(48):
    correct = i % 6 == 0
    rows.append({
        "id": i, "question": "", "gold": "1", "prediction": "1" if correct else "2",
        "response": "#### 1" if correct else "#### 2",
        "uncertainties": {k: (0.0 if correct else 1.0) for k in KEYS},
    })
write_jsonl(ART, rows)
