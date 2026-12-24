"""Does the 4B succeed more often when it sees one of its own successful attempts from the same start?
hint.py build SIGNAL_DIR OUT   hints for the states with both outcomes; the shortest success is shown
hint.py table HINT_RUN PLAIN_RUN"""
import collections, glob, json, os, random, sys
from next_hint import route
ok = lambda r: bool(r["success"] and r["end_reason"] in ("model_done", "done_after_rejections") and not r.get("infra_error")); J = lambda f: json.load(open(f))
def by_state(d):
    g = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{d}/r*/t*/result.json")): g[f.split("/")[-2]].append(f[:-12])
    return g
if sys.argv[1] == "build":
    out = sys.argv[3]; os.makedirs(out + "/txt", exist_ok=True); P = []
    for k, D in sorted(by_state(sys.argv[2]).items()):
        W = [d for d in D if ok(J(d + "/result.json"))]
        if not 0 < len(W) < len(D): continue
        E = min((J(d + "/episode.json") for d in W), key=lambda e: (len(e["steps"]), e["seconds"])); L = []
        for i, x in enumerate(x for x in E["steps"] if x.get("call")):
            r = x.get("result") or {}; c = r.get("code") or ("all checks passed" if r.get("all_pass") else "checks not passed" if "all_pass" in r else "OK"); L.append(f"{i + 1}. {json.dumps(x['call'], ensure_ascii=False)} -> {c}")
        open(f"{out}/txt/{k}.txt", "w").write("An earlier attempt at this same task, from this same start, succeeded with these calls:\n" + "\n".join(L) + "\nUse it as a guide, but check the current image and results at every step.\n"); json.dump(route(E["steps"]), open(f"{out}/txt/{k}.json", "w")); P.append([int(v[1:]) for v in k.split("_")])
    json.dump(P, open(out + "/pairs.json", "w")); print(len(P), "states with a hint")
else:
    A, B = by_state(sys.argv[2]), by_state(sys.argv[3]); K = sorted(set(A) & set(B)); R = lambda D: sum(ok(J(d + "/result.json")) for d in D) / len(D); X = [(R(A[k]), R(B[k])) for k in K]; g = random.Random(0); m = lambda v: 100 * sum(v) / len(v)
    d = [a - b for a, b in X]; bs = sorted(m(g.choices(d, k=len(d))) for _ in range(5000)); n = sum(len(A[k]) for k in K), sum(len(B[k]) for k in K)
    print(f"states {len(K)} episodes {n}  hint {m([a for a, _ in X]):.1f}%  plain {m([b for _, b in X]):.1f}%  difference {m(d):+.1f} points, 95% interval {bs[125]:+.1f}..{bs[4874]:+.1f}")
