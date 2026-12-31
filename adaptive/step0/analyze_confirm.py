"""Table 0 from OUT/episodes.jsonl:   analyze_confirm.py runs/step0 [--base base4b --distilled ta4b]
Success = the planner ended the episode itself and the simulator says that the task is solved. A continuation that breaks off counts as a failure.
Intervals: 95 % bootstrap over tasks, then scenes (stage 2's boot)."""
import argparse, json, math, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("TA_REPO", Path(os.environ.get("TA_ROOT", ".")) / "bench/repo")) / "eval"))
from analyze_fork import boot, fmt  # noqa: E402


def dynamic(r):
    """the rule, fixed before the first run: one more look only if an earlier check that failed or could not be measured was left out."""
    return r["confirm"] if r["left"] or r["null"] else r["base"]


def report(rows, B, D):
    first = {(r["planner"], r["scene"]): r for r in rows if r["rep"] == 0}
    d = lambda r: int(r["confirm"]) - int(r["base"])
    for p in (B, D):
        X = [r for (q, _), r in first.items() if q == p]
        if len(X) < 2: print(f"{p}: {len(X)} episodes"); continue
        n, sv, br = len(X), sum(d(r) == 1 for r in X), sum(d(r) == -1 for r in X)
        wrong, right = [r for r in X if r["asked"] and not r["base"]], [r for r in X if r["asked"] and r["base"]]
        disc = (sv + br) / n
        never, always, dyn = ([int(f(r)) for r in X] for f in (lambda r: r["base"], lambda r: r["confirm"], dynamic))
        name, fixed = max((("never ask", never), ("always ask", always)), key=lambda q: sum(q[1]))      # chosen on these same episodes: favours the fixed harness
        print(f"{p:7s} n {n}  base {100 * sum(r['base'] for r in X) / n:5.1f}  confirm {100 * sum(r['confirm'] for r in X) / n:5.1f}  "
              f"confirm - base {fmt(boot([d(r) for r in X], [r['task'] for r in X]))}  saved {sv} broken {br}")
        print(f"        asked in {sum(r['asked'] for r in X)}: wrongly accepted {len(wrong)}, now solved {sv}; rightly accepted {len(right)}, now broken {br}, "
              f"moved something {sum(r['moved'] for r in right)}; extra calls {sum(r['confirm_calls'] - r['base_calls'] for r in X) / n:.1f} per episode; "
              f"broke off {sum(r['asked'] and r['confirm_end'] == 'invalid_model_output' for r in X)}")
        print(f"        results that differ {100 * disc:.1f} %  -> scenes for +-5 points at 80 % power, ignoring the spread between tasks: {math.ceil(7.84 * disc / .0025)}")
        print(f"        dynamic (ask only if a check was left out: {sum(bool(r['left'] or r['null']) and r['asked'] for r in X)} times) {100 * sum(dyn) / n:5.1f}  "
              f"dynamic - best fixed ({name}) {fmt(boot([a - b for a, b in zip(dyn, fixed)], [r['task'] for r in X]))}")
    K = sorted({s for p, s in first if p == B} & {s for p, s in first if p == D})
    if len(K) > 1:
        x = boot([d(first[D, s]) - d(first[B, s]) for s in K], [first[D, s]["task"] for s in K])
        print(f"{D} minus {B}, (confirm - base) on the same {len(K)} scenes: {fmt(x)}")
    tw = [(first.get((r["planner"], r["scene"])), r) for r in rows if r["rep"] == 1]
    tw = [(a, b) for a, b in tw if a]
    if tw: print(f"played twice: {len(tw)}, base result changed {sum(a['base'] != b['base'] for a, b in tw)}, confirm result changed {sum(a['confirm'] != b['confirm'] for a, b in tw)}")
    print("PILOT: direction and sample size only, no conclusion.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir"); ap.add_argument("--base", default="base4b"); ap.add_argument("--distilled", default="ta4b"); a = ap.parse_args()
    report([json.loads(l) for l in open(Path(a.dir) / "episodes.jsonl")], a.base, a.distilled)
