"""l90.py pairs OUT [STATE ...]   all 90 LIBERO-90 tasks x the given saved states (training only, default 10 11); task number 1000+i
l90.py table RUN                how many states were solved always, sometimes, never"""
import collections, glob, json, os, sys
if sys.argv[1] == "pairs":
    o = sys.argv[2]; S = [int(x) for x in sys.argv[3:]] or [10, 11]; os.makedirs(os.path.dirname(o), exist_ok=True)
    json.dump([[1000 + t, s] for s in S for t in range(90)], open(o, "w")); print(90 * len(S), "states")
else:
    g = collections.defaultdict(list); bad = 0
    for f in glob.glob(sys.argv[2] + "/r*/t*/result.json"):
        r = json.load(open(f))
        if r.get("infra_error"): bad += 1; continue
        g[f.split("/")[-2]].append(bool(r["success"] and r["end_reason"] in ("model_done", "done_after_rejections")))
    n = sum(map(len, g.values())); a = sum(all(v) for v in g.values()); z = sum(not any(v) for v in g.values())
    print(f"states {len(g)} episodes {n} success {100 * sum(map(sum, g.values())) / max(1, n):.1f}%  always {a}  mixed {len(g) - a - z}  never {z}  infra errors {bad}")
