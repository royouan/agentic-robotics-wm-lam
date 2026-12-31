"""RoboTwin episodes 4-9: arm A (two seeds) against the original, paired by (task, episode), 50 tasks resampled. rule fixed 12-31 05:35. usage: rt_cmp.py MODEL...   run from the work folder"""
import ast, random, re, sys
ok = lambda r: bool(r["success"]) and r["finished_reason"] in ("model_done", "done_after_rejections"); D = {}
import glob
for f in glob.glob("logs/rt2_[01].txt") + glob.glob("logs/rt_*.txt"):
    for l in open(f, errors="ignore"):
        m = re.match(r"(\S+) (\S+) (\S+) (\d+) rc \d+ whole (\d+)s (\{.*\})", l)
        if m and 4 <= int(m[4]) <= 9:
            try: D.setdefault(m[2], {})[m[3], int(m[4])] = ast.literal_eval(m[6])
            except (ValueError, SyntaxError): pass
MS = sys.argv[1:]; K = sorted(set.intersection(*(set(D[m]) for m in ["ta4b"] + MS))); T = sorted({k[0] for k in K}); print("episodes", len(K), "tasks", len(T))
for m in ["ta4b"] + MS: print(f"{m:6} n {len(D[m])} strict {100*sum(ok(D[m][k]) for k in K)/len(K):.1f} any end {100*sum(bool(D[m][k]['success']) for k in K)/len(K):.1f} wall timeouts {sum(D[m][k]['finished_reason']=='wall_timeout' for k in K)}")
def cmp(a, name):
    d = {k: sum(ok(D[m][k]) for m in a) / len(a) - ok(D["ta4b"][k]) for k in K}; B = {t: [v for k, v in d.items() if k[0] == t] for t in T}; g = random.Random(0); q = []
    for _ in range(10000): x = [v for t in g.choices(T, k=len(T)) for v in B[t]]; q.append(100 * sum(x) / len(x))
    q.sort(); print(f"{name:20} {100*sum(d.values())/len(K):+.1f} [{q[250]:+.1f}, {q[9749]:+.1f}]")
for m in MS: cmp([m], m + " - original")
cmp(MS, "mean - original")
