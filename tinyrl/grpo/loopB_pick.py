"""loopB tables. Block for the trained arm (fixed beforehand): most strict successes among the four single blocks at g25; ties: fewer regressions, then the earlier block."""
import glob, json, math, sys
DONE = ("model_done", "done_after_rejections"); ok = lambda r: bool(r["success"] and r["end_reason"] in DONE)
load = lambda t: {f.split("/")[-2]: json.load(open(f)) for f in glob.glob(f"runs/loopB/eval_{t}/t*/result.json")}
def row(n, d, B):
    k = [e for e in d if e in B]; u = sum(ok(d[e]) and not ok(B[e]) for e in k); w = sum(ok(B[e]) and not ok(d[e]) for e in k); s = sum(map(ok, d.values())); N = len(d)
    p = min(1, 2 * sum(math.comb(u + w, i) for i in range(min(u, w) + 1)) / 2 ** (u + w)) if u + w else 1
    print(f"{n:12} {s}/{N} {100*s/N:.1f}% up {u} down {w} p {p:.2f} timeouts {sum(r['end_reason']=='budget' for r in d.values())} calls {sum(r['calls'] for r in d.values())/N:.1f} llm {sum(r['llm_s'] for r in d.values())/N:.1f}s"); return s, -w
if len(sys.argv) > 1:
    B = load("zero"); S = load("sd")
    for n in ("zero", "sd", "sdloop"):
        d = load(n); d and row(n, d, B)
    if S and load("sdloop"): print("against sd:"); row("sdloop", load("sdloop"), S)
else:
    B = load("base_orig"); T = {}
    for v in ("orig", "8-12x2g25", "12-16x2g25", "16-20x2g25", "20-24x2g25", "12-20x2g25", "12-16x2g50", "12-16x2g100"):
        d = load("base_" + v)
        if not d: print(v, "missing"); continue
        x = row(v, d, B)
        if v in ("8-12x2g25", "12-16x2g25", "16-20x2g25", "20-24x2g25") and len(d) == len(B): T[v] = x
    if T: print("BLOCK", max(T, key=T.get).split("g")[0])
