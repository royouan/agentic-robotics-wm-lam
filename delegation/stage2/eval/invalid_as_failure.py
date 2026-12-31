"""The tables of analyze_fork.py, but a continuation that ended in invalid model output counts as a failure instead of being dropped.

  python eval/invalid_as_failure.py runs/stage2 [BASE DISTILLED]
"""
import collections
import sys

import analyze_fork as A

F, S = A.load(sys.argv[1])
print(collections.Counter((r["point"], r["planner"], r["option"], r["end"]) for r in F if not r["valid"]))
for r in F:
    if r["end"] == "invalid_model_output":
        r["valid"], r["strict"] = True, False
A.report(F, S, *(sys.argv[2:4] or ("base4b", "ta4b")))
