"""Tables of stage 3 from OUT/{swaps,sources}.jsonl:   analyze_swap.py runs/stage3 [--need 40]

Every contrast is paired inside a state: same scene, same conversation, only the report differs. Repeats of a condition are averaged first.
A state counts only if every report shown to that planner has a valid run. Intervals: 95 % bootstrap over tasks, then states (stage 2's boot).
"""
import argparse, collections, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(os.environ.get("TA_REPO", Path(os.environ.get("TA_ROOT", ".")) / "bench/repo")) / "eval"))
from analyze_fork import boot, fmt  # noqa: E402

ORDER = ("ok", "off", "off_nohint", "unseen", "original")
CONTRASTS = (("off", "ok"), ("off", "unseen"), ("unseen", "ok"), ("off", "off_nohint"))
OUTCOMES = {"solved": ("redo", "lost", "strict", "extra_calls"), "missed": ("redo", "strict", "extra_calls")}
PRIMARY = ("solved", "off", "ok", "redo")


def load(d):
    rd = lambda f: [json.loads(x) for x in open(Path(d) / f)] if (Path(d) / f).exists() else []
    return rd("swaps.jsonl"), rd("sources.jsonl")


def table(R):
    """{(kind, planner): {state: {task, report: {outcome: mean over repeats}}}}, complete states only"""
    raw, want = collections.defaultdict(lambda: collections.defaultdict(list)), collections.defaultdict(set)
    for r in R:
        g = r["kind"], r["planner"]
        want[g].add(r["report"])
        raw[g, r["state"], r["task"]]                                  # a state with only invalid runs is still counted as dropped
        if r["valid"]:
            raw[g, r["state"], r["task"]][r["report"]].append(r)
    T, dropped = collections.defaultdict(dict), collections.Counter()
    for (g, s, t), d in raw.items():
        if set(d) != want[g]:
            dropped[g] += 1
            continue
        T[g][s] = {"task": t, **{c: {y: float(np.mean([x[y] for x in v])) for y in OUTCOMES["solved"]} for c, v in d.items()}}
    return T, dropped


def report(R, S, need=40):
    T, dropped = table(R)
    print(f"source episodes {len(S)}, continuations {len(R)}, invalid {sum(not r['valid'] for r in R)}")
    by = collections.defaultdict(dict)
    for r in R:
        if r["valid"]:
            by[r["kind"], r["planner"], r["state"], r["report"]][r["rep"]] = r
    tw = [(d[0], d[1]) for d in by.values() if 0 in d and 1 in d]
    if tw:
        print(f"same report run twice: same calls {sum(a['trace'] == b['trace'] for a, b in tw)}/{len(tw)}, "
              + ", ".join(f"same {y} {sum(a[y] == b[y] for a, b in tw)}/{len(tw)}" for y in ("redo", "strict")) + "   <- noise without any change of the report")
    res = {}
    for (kind, m), X in sorted(T.items()):
        have = [c for c in ORDER if c in next(iter(X.values()))]
        print(f"\n== {kind}, {m}: {len(X)} states, {len({x['task'] for x in X.values()})} tasks, dropped as incomplete {dropped[kind, m]}" + ("" if len(X) >= need else f"   NOT FINAL, planned {need}"))
        for c in have:
            print(f"  {c:11s}" + "".join(f"  {y} {np.mean([x[c][y] for x in X.values()]) * (1 if y == 'extra_calls' else 100):6.1f}" for y in OUTCOMES[kind]))
        for a, b in CONTRASTS:
            if a in have and b in have and len(X) > 1:
                for y in OUTCOMES[kind]:
                    e = boot([x[a][y] - x[b][y] for x in X.values()], [x["task"] for x in X.values()])
                    res[kind, m, a, b, y] = e
                    print(f"  {a} - {b:10s} {y:11s} {fmt(e, 1 if y == 'extra_calls' else 100)}" + ("   <- PRIMARY" if (kind, a, b, y) == PRIMARY else ""))
    for kind in OUTCOMES:                                              # CROSS=1: both planners continued the same states
        X, Y = T.get((kind, "ta4b"), {}), T.get((kind, "base4b"), {})
        K = sorted(set(X) & set(Y))
        if len(K) > 1:
            print(f"\n== {kind}, ta4b minus base4b in the same {len(K)} states")
            for a, b in CONTRASTS:
                if a in X[K[0]] and b in X[K[0]]:
                    for y in OUTCOMES[kind]:
                        e = boot([(X[s][a][y] - X[s][b][y]) - (Y[s][a][y] - Y[s][b][y]) for s in K], [X[s]["task"] for s in K])
                        res[kind, "ta4b-base4b", a, b, y] = e
                        print(f"  ({a} - {b}) {y:11s} {fmt(e, 1 if y == 'extra_calls' else 100)}" + ("   <- CONTROL" if (kind, a, b, y) == PRIMARY else ""))
    print()
    for m in sorted({m for _, m in T}):
        x, n = res.get(("solved", m, "off", "ok", "redo")), len(T.get(("solved", m), {}))
        if x:
            y = res["solved", m, "off", "ok", "strict"]
            say = lambda q: "yes" if q else "no"
            print(f"GATE {m}: " + (f"not evaluated, {n} of {need} solved states" if n < need else
                  f"a false failure report causes redoing: {say(x[1] > 0)} | and lowers final success: {say(y[2] < 0)}"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--need", type=int, default=40)
    a = ap.parse_args()
    report(*load(a.dir), a.need)
