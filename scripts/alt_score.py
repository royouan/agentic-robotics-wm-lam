"""Headroom: best-of-options (perfect foresight) vs one fixed option vs a rule chosen on the other seeds."""
import json, glob, sys, collections
R = [json.loads(l) for f in sorted(glob.glob(sys.argv[1])) for l in open(f)]
err = [r for r in R if r.get("error")]; S = collections.defaultdict(dict)
for r in R:
    if not r.get("error"): S[(r["cond"], r["task"], r["seed"], r["k"], r["tool"])][r["option"]] = r
NO = {k for k, s in S.items() if any(True for x in s.values()) and next(iter(s.values()))["recorded_code"] == "NOT_HELD"}
ctl = [s["recorded"] for s in S.values() if "recorded" in s and s["recorded"]["log"]]
print("branches", len(R), "errors", len(err), "states", len(S), "episodes", len({k[:3] for k in S}), "not-held states", len(NO))
print("control repeats the recorded code %d/%d; mismatches %s" % (sum(c["log"][0][1] == c["recorded_code"] for c in ctl), len(ctl), collections.Counter((c["recorded_code"], c["log"][0][1]) for c in ctl if c["log"][0][1] != c["recorded_code"]).most_common(6)))
print("recorded codes", collections.Counter((k[4], next(iter(s.values()))["recorded_code"]) for k, s in S.items()).most_common())
w = lambda ks, o: sum(S[k].get(o, {}).get("success", False) for k in ks)
def rule(ks):                                              # best option per tool, picked without the tested seed
    n = 0
    for k in ks:
        o = [j for j in S if j[4] == k[4] and j[2] != k[2]]; ops = sorted({x for j in o for x in S[j]})
        n += bool(ops) and S[k].get(max(ops, key=lambda x: w(o, x)), {}).get("success", False)
    return n
def line(n, ks):
    if not ks: return
    ops = sorted({o for k in ks for o in S[k]} - {"recorded"})
    print(f"{n:30} states {len(ks):3} | any works {sum(any(x['success'] for x in S[k].values()) for k in ks):3} | rule {rule(ks):3} | recorded {w(ks,'recorded'):3} | " + ", ".join(f"{o} {w(ks,o)}" for o in ops))
line("ALL", list(S))
for tool in ("grasp", "place"):
    ks = [k for k in S if k[4] == tool]; line(tool, ks)
    for c in ("earth", "still", "drift"):
        for t in sorted({k[1] for k in ks}): line(f"  {c} {t}", [k for k in ks if k[0] == c and k[1] == t])
print("states by number of working options", sorted(collections.Counter((sum(x["success"] for x in s.values()), len(s)) for s in S.values()).items()))
print("states with ep_success", sum(next(iter(s.values()))["ep_success"] for s in S.values()))
for r in err[:3]: print("ERR", r["option"], r["error"])
