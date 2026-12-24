"""Layer repetition, stage A table and the pre-fixed pick (LOOP_PLAN_LIBERO.md): rank by strict successes among the candidates whose tool calls are >= 90% valid; ties: fewer regressions, then fewer layers. The top 2 are compared again on 150 new episodes (state 3); only that decides the pick."""
import glob, json, os, sys
R = sys.argv[1]; SC = sys.argv[2]; CAND = ["8-12x2", "12-16x2", "16-20x2", "20-24x2", "12-20x2", "12-16x3"]; DONE = ("model_done", "done_after_rejections")
def load(v): return {f.split("/")[-2]: json.load(open(f)) for f in glob.glob(f"{R}/eval_base_{v}/t*/result.json")}
ok = lambda r: bool(r["success"] and r["end_reason"] in DONE)
def valid(v):
    try: x = [json.loads(l)["valid"] for l in open(f"{SC}/{v}.jsonl")]; return sum(x) / len(x)
    except (FileNotFoundError, ZeroDivisionError): return None
def extra(v): a, b = v.split("-"); b, r = b.split("x"); return (int(b) - int(a)) * (int(r) - 1)
B = load("orig"); T = {}; print(f"{'model':9} n  success up down timeout calls sec valid")
for v in ["orig", *CAND, "4-8x2", "24-28x2"]:
    d = load(v)
    if not d: print(v, "missing"); continue
    k = [e for e in d if e in B]; up = sum(ok(d[e]) and not ok(B[e]) for e in k); dn = sum(ok(B[e]) and not ok(d[e]) for e in k); s = sum(map(ok, d.values())); n = len(d); q = valid(v)
    print(f"{v:9} {n} {s:4} ({100*s/n:.0f}%) {up:3} {dn:3} {sum(r['end_reason']=='budget' for r in d.values()):3} {sum(r['calls'] for r in d.values())/n:5.1f} {sum(r['seconds'] for r in d.values())/n:5.0f} {q if q is None else round(q,3)}")
    if v in CAND and n == len(B) and q is not None and q >= .9: T[v] = (s, -dn, -extra(v))
TOP = sorted(T, key=T.get, reverse=True)[:2]; print("TOP2", *TOP)
def rate(d, ks): return sum(ok(d[e]) for e in ks)
def val(v): return {f.split("/")[-2]: json.load(open(f)) for f in glob.glob(f"{R}/eval_base_val_{v}/t*/result.json")}
O = val("orig")                                            # second look: all 150 tasks, initial state 3
if O:
    V = {v: val(v) for v in TOP}; V = {v: d for v, d in V.items() if d.keys() == O.keys()}
    for v, d in V.items(): print(f"val {v} {rate(d, O)}/{len(O)} original {rate(O, O)} up {sum(ok(d[e]) and not ok(O[e]) for e in O)} down {sum(ok(O[e]) and not ok(d[e]) for e in O)} timeouts {sum(r['end_reason']=='budget' for r in d.values())}/{sum(r['end_reason']=='budget' for r in O.values())}")
    if V:
        p = max(V, key=lambda v: (rate(V[v], O), T[v])); print("PICK", p, "above_original" if rate(V[p], O) > rate(O, O) else "not_above_original")
