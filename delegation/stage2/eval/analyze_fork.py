"""Stage 2 and 3 tables from runs/stage2/{forks,sources}.jsonl.

  python eval/analyze_fork.py runs/stage2 --base base4b --distilled ta4b

  effect   delta_m(point) = P(success | m, harness decides) - P(success | m, planner decides), same restored states
  H1       D = delta_base - delta_distilled on the states both planners continued. PRIMARY: DP3_grasp, local success
  H2 / H3  a one-question rule per point (observable features only), always chosen on the OTHER tasks, against the best fixed choice
  value    effect x how often the point fires in that planner's own episodes = expected change of whole-episode success

Intervals: 95% bootstrap over tasks, then states. "oracle" picks the better option per state after seeing both results; it is an
upper bound that selection alone can produce, never a result.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

PRIMARY = ("DP3_grasp", "local")
SKIP = {"dropped", "room"}


def load(d):
    F = [json.loads(x) for x in open(Path(d) / "forks.jsonl")]
    S = [json.loads(x) for x in open(Path(d) / "sources.jsonl")]
    return F, S


def boot(v, tasks, reps=3000, seed=7):
    v, rng, by = np.asarray(v, float), np.random.default_rng(seed), collections.defaultdict(list)
    for i, t in enumerate(tasks):
        by[t].append(i)
    g = [np.array(x) for x in by.values()]
    out = [v[np.concatenate([g[j][rng.integers(0, len(g[j]), len(g[j]))] for j in rng.integers(0, len(g), len(g))])].mean() for _ in range(reps)]
    return float(v.mean()), *map(float, np.percentile(out, [2.5, 97.5]))


def fmt(x, k=100):
    return f"{k * x[0]:+6.1f} [{k * x[1]:+6.1f}, {k * x[2]:+6.1f}]"


def table(F):
    """{(point, planner): {state: dict(task, source, features, strict=(a0, a1), local=(a0, a1))}} from valid first runs."""
    raw, T = collections.defaultdict(dict), collections.defaultdict(dict)
    for r in F:
        if r["rep"] == 0 and r["valid"]:
            raw[r["point"], r["planner"], r["state"]][r["option"]] = r
    for (p, m, s), d in raw.items():
        if len(d) == 2:
            a = d["a0"]
            T[p, m][s] = dict(task=a["task"], source=a["source"], features={k: v for k, v in a["features"].items() if k not in SKIP},
                              strict=(int(a["strict"]), int(d["a1"]["strict"])), local=(int(a["local"]), int(d["a1"]["local"])))
    return T


def gain(x, y="strict"):
    return x[y][1] - x[y][0]


def rules(X):
    """constants plus single questions; each rule is features -> use the harness?"""
    out = [("never", lambda f: False), ("always", lambda f: True)]
    for k in sorted({k for x in X for k in x["features"]}):
        v = [x["features"][k] for x in X if k in x["features"]]
        if all(isinstance(q, (int, float)) and not isinstance(q, bool) for q in v) and len(set(v)) > 3:
            for q in sorted(set(np.quantile(v, [.25, .5, .75]).tolist())):
                out += [(f"{k} > {q:g}", lambda f, k=k, q=q: f.get(k, q) > q), (f"{k} <= {q:g}", lambda f, k=k, q=q: f.get(k, q) <= q)]
        else:
            out += [(f"{k} = {q}", lambda f, k=k, q=q: f.get(k) == q) for q in sorted(set(v), key=str)]
    return out


def best(X, only_fixed=False, support=8):
    """rule with the highest mean gain; a question must beat the best constant and act on at least `support` states."""
    R = rules(X)
    val = lambda r: np.mean([gain(x) * r[1](x["features"]) for x in X])
    top = max(R[:2], key=val)
    if not only_fixed:
        for r in R[2:]:
            n = sum(r[1](x["features"]) for x in X)
            if support <= n <= len(X) - support and val(r) > val(top) + 1e-9:
                top = r
    return top


def leave_task_out(X, eval_on, only_fixed):
    """gain per evaluated state when the rule was chosen without that state's task."""
    out = []
    for x in eval_on:
        tr = [z for z in X if z["task"] != x["task"]]
        out.append(gain(x) * best(tr, only_fixed)[1](x["features"]) if tr else 0)
    return out


def report(F, S, B, D):
    T = table(F)
    n = collections.Counter(s["source"] for s in S)
    bad = sum(not r["valid"] for r in F)
    print(f"source episodes {dict(n)}, continuations {len(F)}, invalid {bad}")
    one = {(r["point"], r["planner"], r["state"], r["option"]): r for r in F if r["rep"] == 0}
    tw = [(one.get((r["point"], r["planner"], r["state"], r["option"])), r) for r in F if r["rep"] == 1 and not (r["point"] == "DP4_done" and r["option"] == "a0")]
    tw = [(a, b) for a, b in tw if a and a["valid"] and b["valid"]]
    if tw:
        print(f"run twice from the same state: same calls {sum(a['trace'] == b['trace'] for a, b in tw)}/{len(tw)}, same result {sum(a['strict'] == b['strict'] for a, b in tw)}/{len(tw)}")
    res = {}
    for p in sorted({k[0] for k in T}):
        print(f"\n== {p}")
        for y in ("local", "strict"):
            if p == "DP4_done" and y == "local":
                continue
            for m in (B, D):
                X = T.get((p, m), {})
                if len(X) > 1:
                    v = [gain(x, y) for x in X.values()]
                    print(f"  {m:8s} {y:6s} planner {100 * np.mean([x[y][0] for x in X.values()]):5.1f}  harness {100 * np.mean([x[y][1] for x in X.values()]):5.1f}  "
                          f"delta {fmt(boot(v, [x['task'] for x in X.values()]))}  rescued {v.count(1)} broken {v.count(-1)}  n {len(v)} tasks {len({x['task'] for x in X.values()})}")
            k = sorted(set(T.get((p, B), {})) & set(T.get((p, D), {})))
            if len(k) > 1:
                x = boot([gain(T[p, B][s], y) - gain(T[p, D][s], y) for s in k], [T[p, B][s]["task"] for s in k])
                res[p, y] = x
                print(f"  H1  D {y:6s} {fmt(x)}  n {len(k)}" + ("   <- PRIMARY" if (p, y) == PRIMARY else ""))
    print("\n== whole-episode value, strict success, points")
    val = {}
    for m in (B, D):
        tot = collections.defaultdict(float)
        for p in sorted({k[0] for k in T}):
            X = list(T.get((p, m), {}).values())
            own = [x for x in X if x["source"] == m]
            rate = sum(s["source"] == m and s["fired"].get(p, {}).get("room", False) for s in S) / max(n[m], 1)
            if len(own) < 2:
                continue
            fixed, rule = np.mean(leave_task_out(X, own, True)), np.mean(leave_task_out(X, own, False))
            orc = np.mean([max(gain(x), 0) for x in own])
            r = {"always harness": np.mean([gain(x) for x in own]), "best fixed": fixed, "rule": rule, "oracle": orc}
            for k, v in r.items():
                tot[k] += rate * v
            print(f"  {m:8s} {p:10s} fires {100 * rate:4.1f}%  " + "  ".join(f"{k} {100 * rate * v:+5.1f}" for k, v in r.items()) + f"   rule on all states: {best(X)[0]}")
        val[m] = dict(tot)
        print(f"  {m:8s} {'TOTAL':10s} {'':11s}  " + "  ".join(f"{k} {100 * v:+5.1f}" for k, v in tot.items()))
    print("\n(points are added as if they never met in one episode, so TOTAL is optimistic)")
    x = res.get(PRIMARY)
    if x:
        h1 = x[1] > 0 or x[2] < 0
        t = val.get(D, {})
        h3 = 100 * t.get("rule", 0) >= 5 and t.get("rule", 0) > t.get("best fixed", 0)
        print(f"GATES  H1 {'yes' if h1 else 'no'} | adaptive rule for {D}: {100 * t.get('rule', 0):+.1f} vs best fixed {100 * t.get('best fixed', 0):+.1f}, needs >= +5.0 and better: {'yes' if h3 else 'no'}")
    return res, val


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--base", default="base4b")
    ap.add_argument("--distilled", default="ta4b")
    a = ap.parse_args()
    report(*load(a.dir), a.base, a.distilled)
