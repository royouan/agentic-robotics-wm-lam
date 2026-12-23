"""AUROC of 'will this call succeed' vs a lookup baseline that never sees the scene. CIs: bootstrap over episodes."""
import json, sys, random, collections
R = [json.loads(l) for l in open(sys.argv[1])]
R.sort(key=lambda r: (r["cond"], r["ep"], r["k"])); prev = {}
for r in R:
    key = (r["cond"], r["ep"]); r["prev_fail"] = prev.get(key, "first"); prev[key] = not r["ok"]
def rate(rows): return (sum(x["ok"] for x in rows) + 1) / (len(rows) + 2)
# baseline is fitted on all rows (in-sample, so slightly too good): leave-one-out rates are anti-correlated with the
# label and would push its AUROC below 0.5, which flatters the model
for r in R:
    for f in (("tool", "cond", "task", "prev_fail"), ("tool", "cond", "prev_fail"), ("tool", "prev_fail"), ("tool",)):
        s = [x for x in R if all(x[a] == r[a] for a in f)]
        if len(s) >= 8: break
    r["base"] = rate(s)
    r["model"] = (r["p_success"] + 1 - r["p_fail"]) / 2 if r["p_success"] is not None and r["p_fail"] is not None else .5
def auc(rows, k):
    P = [x[k] for x in rows if x["ok"]]; N = [x[k] for x in rows if not x["ok"]]
    return sum((p > n) + .5 * (p == n) for p in P for n in N) / (len(P) * len(N)) if P and N else None
def boot(rows, B=1000):
    g = collections.defaultdict(list)
    for x in rows: g[(x["cond"], x["ep"])].append(x)
    ks = list(g); rnd = random.Random(0); a, d = [], []
    for _ in range(B):
        s = [x for k in rnd.choices(ks, k=len(ks)) for x in g[k]]; m, b = auc(s, "model"), auc(s, "base")
        if m is not None: a.append(m); d.append(m - b)
    q = lambda v: (sorted(v)[int(.025 * len(v))], sorted(v)[int(.975 * len(v))]) if v else (0, 0)
    return q(a), q(d)
print("steps", len(R), "episodes", len({(r["cond"], r["ep"]) for r in R}), "ok rate %.2f" % (sum(r["ok"] for r in R) / len(R)))
S = [("all", R)] + [(t, [r for r in R if r["tool"] == t]) for t in ("grasp", "place", "push")] + [(c, [r for r in R if r["cond"] == c]) for c in ("earth", "still", "drift")] + [("first tries", [r for r in R if r["prev_fail"] == "first"])]
for n, rows in S:
    if auc(rows, "model") is None: print(f"{n:12} n={len(rows)} one class only"); continue
    ca, cd = boot(rows)
    print(f"{n:12} n={len(rows):4} fail={sum(not r['ok'] for r in rows):4} AUROC model {auc(rows,'model'):.2f} [{ca[0]:.2f},{ca[1]:.2f}] baseline {auc(rows,'base'):.2f} diff [{cd[0]:+.2f},{cd[1]:+.2f}]")
F = [r for r in R if not r["ok"]]; G = [r for r in R if r["ok"]]
print("failures the model warns about: forced %d/%d, after reasoning %d/%d" % (sum(r["model"] < .5 for r in F), len(F), sum(r["think_yes"] is False for r in F), len(F)))
print("false alarms on successes:      forced %d/%d, after reasoning %d/%d" % (sum(r["model"] < .5 for r in G), len(G), sum(r["think_yes"] is False for r in G), len(G)))
print("no parsed reasoning answer", sum(r["think_yes"] is None for r in R))
