"""Tasks for the focused GRPO: 60 measured training pairs (states 10-39), original model at temperature 1, two sets of 8 runs pooled.
Fixed rule: both outcomes seen, at most 2 of 16 timeouts, then the 16 success rates closest to 50% (ties: fixed random order).   focus_pick.py SIGNAL_DIR OUT.json"""
import json, os, random, sys
D = ("model_done", "done_after_rejections"); H = os.path.dirname(os.path.abspath(__file__)); X = []
F = H + "/first_signal.json"; from pairs import P      # optional earlier set of 8 runs per pair: [{"task", "state", "n", "ok", "timeouts"}]
for x in json.load(open(F)) if os.path.exists(F) else [dict(task=t, state=s, n=0, ok=0, timeouts=0) for t, s in P]:
    R = [json.load(open(f)) for i in range(8) if os.path.exists(f := f"{sys.argv[1]}/r{i}/t{x['task']}_s{x['state']}/result.json")]
    x["n"] += len(R); x["ok"] += sum(bool(r["success"] and r["end_reason"] in D) for r in R); x["timeouts"] += sum(r["end_reason"] == "budget" for r in R); X.append(x)
random.Random(0).shuffle(X); C = [x for x in X if 0 < x["ok"] < x["n"] and x["timeouts"] <= x["n"] / 8]; C.sort(key=lambda x: abs(x["ok"] / x["n"] - .5)); C = C[:16]
print("eligible picks", len(C), *[f"t{x['task']}_s{x['state']}:{x['ok']}/{x['n']}(to {x['timeouts']})" for x in C]); assert len(C) == 16
json.dump(sorted(x["task"] for x in C), open(sys.argv[2], "w"))
