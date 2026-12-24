"""usage: signal_report.py OUT   mixed-group rate, success at temperature 1 vs 0 on the same pairs (official strict success)"""
import json, sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from pairs import P
O = sys.argv[1]; DONE = ("model_done", "done_after_rejections")
def get(r, t, s):
    f = f"{O}/{r}/t{t}_s{s}/result.json"
    if not os.path.exists(f): return None
    d = json.load(open(f)); return None if d.get("infra_error") else d
ok = lambda d: int(d["end_reason"] in DONE and bool(d["success"]))
G, ends, cell = [], collections.Counter(), collections.defaultdict(list)
for t, s in P:
    g = [get(f"r{i}", t, s) for i in range(8)]; z = get("greedy", t, s)
    for d in g:
        if d: ends[d["end_reason"]] += 1
    if None in g or z is None: continue
    k = sum(map(ok, g)); G.append((t, s, k, ok(z))); cell[("spatial", "object", "goal")[t // 50]].append(k); cell[("base", "lan", "object*", "swap", "task")[t % 50 // 10]].append(k)
n = len(G); print("complete groups", n, "of", len(P), "| endings at T=1", dict(ends))
if n:
    print("mixed groups %.1f%%" % (100 * sum(0 < g[2] < 8 for g in G) / n), "| all success", sum(g[2] == 8 for g in G), "all fail", sum(g[2] == 0 for g in G))
    print("success T=1 %.1f%%" % (100 * sum(g[2] for g in G) / 8 / n), "| T=0 %.1f%%" % (100 * sum(g[3] for g in G) / n))
    print("successes per group", sorted(collections.Counter(g[2] for g in G).items()))
    for c, k in cell.items(): print(f"  {c:8s} groups {len(k):2d} mixed {sum(0 < x < 8 for x in k):2d} success {100*sum(k)/8/len(k):.0f}%")
