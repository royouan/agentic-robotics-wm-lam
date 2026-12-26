"""head(): simulated continuations with known success rates; the estimate must match the true gain of the selection rule, and be 0 when all calls are equal"""
import os, sys, random, tempfile, io, contextlib, re
os.environ.update(KEEP="1000", KA="2", KB="3", VS_OWN="1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import branch as b
def sim(rates, n=3000):
    P = [dict(id=f"p{i}", task=str(i % 72), group="mixed", tool="place", diag=i % 4 == 0, cands=[0, 1, 2]) for i in range(n)]; T = {}; g = random.Random(5)
    for p in P:
        q = rates[:]; g.shuffle(q)
        for i in range(3): T[p["id"], i, "A"] = [g.random() < q[i] for _ in range(6 if p["diag"] else 2)]; T[p["id"], i, "B"] = [g.random() < q[i] for _ in range(3)]
    b.J = lambda f: dict(mixed=1) if "groups" in f else P; b.ready = lambda o, part=False: P; b.tries = lambda o, p, i, s: (T[p["id"], i, s], [])
    f = io.StringIO()
    with contextlib.redirect_stdout(f): b.head("x")
    print(rates); print(f.getvalue()); return {m[0].strip(): float(m[1]) for m in re.findall(r"^(.+?)\s+points\s+\d+ .*?recorded\s+([+-][\d.]+) \[", f.getvalue(), re.M)}
x = sim([.5, .5, .5]); assert abs(x["all points"]) < 2.5, x
x = sim([.5, .5, .7]); assert abs(x["all points"] - 3.2) < 2.5, x; assert x["diagnostic, 6 runs"] > x["diagnostic, 1 runs"], x
print("OK")
