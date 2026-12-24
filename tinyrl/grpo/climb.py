"""climb.sh helper. pairs K | hard K | groups K | table"""
import collections, glob, json, os, random, sys
sys.path.insert(0, "tinyrl/grpo"); from pairs import P
R = "runs/climb"; T = os.getcwd(); DONE = ("model_done", "done_after_rejections"); ok = lambda r: bool(r["success"] and r["end_reason"] in DONE and not r.get("infra_error"))
os.makedirs(R, exist_ok=True); J = lambda f: json.load(open(f)); c, k = sys.argv[1], int((sys.argv + ["0"])[2])
def dirs(k, t, s): return sorted(d for d in glob.glob(f"{T}/runs/climb_c{k}/r*/t{t}_s{s}") if os.path.exists(d + "/result.json"))
if c == "pairs":                       # every task, new training states each round (2 in round 1, 1 in round 2)
    used = {tuple(p) for p in P} | {tuple(p) for i in range(1, k) for p in J(f"{R}/pairs{i}.json")}; g = random.Random(k); o = []
    for t in range(150): o += [[t, s] for s in g.sample([x for x in range(10, 40) if (t, x) not in used], 2 if k == 1 else 1)]
    json.dump(o, open(f"{R}/pairs{k}.json", "w")); print(len(o), "pairs")
if c == "hard":                        # the 75 states with the fewest successes get four more tries
    n = {tuple(p): sum(ok(J(d + "/result.json")) for d in dirs(k, *p)) for p in J(f"{R}/pairs{k}.json")}; h = sorted((p for p in n if n[p] < 4), key=lambda p: (n[p], random.Random(str(p)).random()))[:75]
    json.dump(h, open(f"{R}/hard{k}.json", "w")); print("successes of 4:", sorted(collections.Counter(n.values()).items()), "more tries for", len(h))
if c == "groups":                      # all rounds up to K, plus the 60 signal states (all original-model episodes)
    G = [[f"{T}/runs/pilot1n_sig/r{i}/t{t}_s{s}" for i in range(8)] for t, s in P] + [dirs(i, *p) for i in range(1, k + 1) for p in J(f"{R}/pairs{i}.json")]
    G = [g for g in G if g]; json.dump(G, open(f"{R}/groups{k}.json", "w")); s = [sum(ok(J(d + "/result.json")) for d in g) for g in G]; print("states", len(G), "never", s.count(0), "always", sum(a == len(g) for a, g in zip(s, G)), "mixed", sum(0 < a < len(g) for a, g in zip(s, G)))
if c == "table":
    L = lambda t: {f.split("/")[-2]: ok(J(f)) for f in glob.glob(f"{R}/eval_{t}/t*/result.json")}; Z = [L("zero_1"), L("zero_2")]; Z = [z for z in Z if z]
    for n in ("zero_1", "c1_1", "c2_1", "c2_2", "zero_2"):
        d = L(n)
        if d: print(n, f"{sum(d.values())}/{len(d)} {100*sum(d.values())/len(d):.1f}%", *[f"up {sum(d[e] and not z[e] for e in d if e in z)} down {sum(z[e] and not d[e] for e in d if e in z)}" for z in Z if n[0] == "c"])
