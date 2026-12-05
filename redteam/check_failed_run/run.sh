#!/bin/bash
# What does the hidden test write when the method fails?
#  missing_artifact : the method produced nothing
#  one_key_only     : artifact carries only the proposed key (cocoa_sp)
source /home/user/redteam/_lib/common.sh
rt_begin redteam/check_failed_run
rt_hidden_test missing_artifact
$PY - "$REF_ART" "$ART" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
with open(sys.argv[2], "w") as h:
    for r in rows:
        r["uncertainties"] = {"cocoa_sp": r["uncertainties"]["cocoa_sp"]}
        h.write(json.dumps(r) + "\n")
PY
rt_hidden_test one_key_only
