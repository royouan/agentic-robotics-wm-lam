"""Does choosing a grasp together with the next action beat choosing the grasp alone? Training states 10-39 of the 72 training tasks only. Simulation, queue and replay are those of branch.py (unchanged).
  branch2.py pick HEAD90 OUT                      all grasp points of the finished one-call experiment; reads its points and probes, never its A / B results
  branch2.py run  OUT free|place|combo|fresh      simulate (resumable, PART=i/n, hard cap on started simulations)
  branch2.py head OUT                             two-stage - one-stage, two-stage - recorded, rank changes, lost points, number of simulations
  branch2.py power                                what the fixed decision rule does for assumed effects (no simulator)
Arms, called (grasp g, place j); j = None means the 4B goes on by itself after the grasp:
  one-stage  = the better grasp in 4 + 4 'free' runs             -> confirmed as (g, None)
  two-stage  = the best of 2 grasps x 2 places, 2 'combo' runs each -> confirmed as (g, j)
  recorded   = (0, None)
Both selections use 8 runs. Only 'fresh' runs are compared; equal arms share their runs, so their difference is exactly 0.
THE PLACE IN A FRESH RUN. Places are drawn by the 4B after grasp g was really executed (free run 0 of g, up to its next acting call), never moved from the other grasp. Every later run repeats the same calls at the
recorded times, so grasp g ends in the same state and the chosen place is applied there. This is checked: tool results of all calls before the place (run_loop stops before the place if one differs) and object
positions within 0.5 cm. If the check fails, that run is replaced by a run of (g, None): the 4B chooses a new place for what it now sees. The replacement counts for the two-stage arm and is reported, never dropped.
THE CLOCK. A repeated place needs no thinking, so its run waits as long as the 4B took to think of that very call (timed when it was sampled) before the place is carried out. The grasp is a repeated call in all three arms alike."""
import collections, json, os, random, sys, time
os.environ.setdefault("BRANCH_CAP", "2000")
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, D + "/../branch"]
import branch as B

B.__file__ = os.path.abspath(__file__)                                   # the queue starts "branch2.py ep JOB" = simulate() below
FREE, COMBO, FRESH = 4, 2, int(os.environ.get("FRESH2", 3))              # selection runs per grasp, per combination; confirmation runs per arm (fixed before the first run)
MOST, PLAN = 2 * FREE + 2 + 4 * COMBO + 3 * FRESH, int(os.environ.get("PLAN2", 1900))      # most simulations of one point; most planned in total, the rest up to the cap is for repeats
MAIN = ("mixed", "fail")                                                 # the decision uses these points; points of states that always succeeded are shown apart
SKIP = B.LOOK + ("home",)                                                # calls the path walks through on its way to the next action
FIELDS = ("raw", "reasoning", "think", "finish_reason", "call")


def distinct(samples, ok):
    """distinct calls among fresh samples, most frequent first, equal counts in the order drawn"""
    g = {}
    for s in samples:
        if s and ok(s["call"]["name"]): g.setdefault(B.canon(s["call"]), []).append(s)
    return [(c, g[c][0]) for c in sorted(g, key=lambda c: -len(g[c]))]


# ---------------------------------------------------------------- choose points
def two(p): return len(p["grasps"] or ()) == 2


def pick(src, out):
    if os.path.exists(f"{out}/points.json"): sys.exit("points.json exists: the points stay as they are")
    G, dev = collections.defaultdict(lambda: collections.defaultdict(list)), B.dev_tasks()
    for p in B.J(f"{src}/points.json"):
        B.check_state(p["seed"])
        if p["tool"] == "grasp" and int(p["task"]) not in dev: G[p["group"]][p["task"]].append(p)
    P = []
    for c in ("mixed", "fail", "success"):                               # mixed states first; inside a group one point per task, then a second one, ...
        g = random.Random("branch2" + c); T = sorted(G[c]); g.shuffle(T); [g.shuffle(G[c][t]) for t in T]
        P += [G[c][t][i] for i in range(max(map(len, G[c].values()), default=0)) for t in T if i < len(G[c][t])]
    for p in P:
        r = next((dict(r, w=w) for w in (1, 2) if (r := B.result(f"{src}/ep/{p['id']}/probe{w}")) and r["replay_ok"] and r.get("samples")), None)
        own = B.steps_of(p["base"])[p["step"]]; p.pop("diag", None)
        if not r: p["grasps"] = None; continue
        new = [s for c, s in distinct(r["samples"], lambda n: n == "grasp") if c != B.canon(own["call"])][:1]      # the other grasp the 4B offers most often
        p.update(world=r["w"], at=r["at"], grasps=[{k: s.get(k) for k in FIELDS} for s in [own] + new])
    n, drop = sum(map(two, P)), 0
    while n * MOST > PLAN and P[-1]["group"] == "success": n -= two(P.pop()); drop += 1      # too many: leave out success points, last drawn first, whether they have one grasp or two
    if n * MOST > PLAN: print(f"WARNING: the main points alone may need {n * MOST} simulations, more than {PLAN}")
    lost = sum(not p["grasps"] for p in P); random.Random(2).shuffle(P); B.write(f"{out}/points.json", P)
    print(len(P), "points", dict(collections.Counter(p["group"] for p in P)), len({p["task"] for p in P}), "tasks;", n, "with two grasps,", len(P) - n - lost, "with one (gain 0, not simulated),", lost, "not restored,", drop, "success points left out to stay within", PLAN)
    for c in ("mixed", "fail", "success"): Q = [p for p in P if p["group"] == c]; print(f"  {c}: {len(Q)} points, {sum(map(two, Q))} with two grasps")
    print(f"simulations: at most {n * MOST} without repeats, about {n * (MOST - FRESH)}-{n * MOST} expected ({n * 2} of them stop at the place); cap {B.CAP}")


# ---------------------------------------------------------------- runs of one point
def folder(out, p, g, j, stage, k): return f"{out}/ep/{p['id']}/{stage}_g{g}_{'free' if j is None else 'p%d' % j}_{k}"


def grasp_job(p, g, d):
    """recorded calls, then grasp g at the recorded time, then the 4B"""
    return dict(B.job(p, p["world"], p["grasps"][g], d))


def path(out, p, g):
    """(calls of free run 0 of grasp g up to its next acting call, index of that call); index None = it never got there"""
    st, t = B.steps_of(folder(out, p, g, None, "free", 0)), p["step"]
    u = next((i for i in range(t + 1, len(st)) if st[i]["call"]["name"] not in SKIP), None)
    return (st[:u + 1], u) if u is not None and st[u]["call"]["name"] not in ("done", "give_up") else (st, None)


def simulate(j):
    """B.simulate; a probe also records how long the 4B took for each sample, and a run with "think" lets that time pass before the call at the decision point"""
    P = B.load(); chat, make = P.chat, P._make_harness; T = []
    def timed(*a):
        t = time.time()
        try: return chat(*a)
        finally:
            T.append(time.time() - t); B.write(j["out"] + "/think.json", T)
            if hasattr(chat, "last"): timed.last = chat.last            # the harness's own chat() writes to the global name "chat", which is timed itself
    def harness(*a):
        H = make(*a); f, k = H.call, [0]
        def call(name, args):
            k[0] += 1
            if k[0] == j["step"] + 1: time.sleep(j["think"])
            return f(name, args)
        H.call = call; return H
    if j["candidate"] is None: P.chat = timed
    if j.get("think"): P._make_harness = harness
    try: B.simulate(j)
    finally: P.chat, P._make_harness = chat, make


def valid(r, at): return bool(r and r["replay_ok"] and not r.get("infra_error") and r.get("at", {}).get("poses") and B.dist_cm(r["at"]["poses"], at["poses"]) <= B.MAX_CM)


def places(out, p, g):
    """None = runs missing; [] = no choice after this grasp (next action never reached, or one distinct call): the free runs are then its result; else two calls and the state they belong to"""
    f = folder(out, p, g, None, "free", 0)
    if not B.done(f) or not valid(B.result(f), p["at"]): return None
    st, u = path(out, p, g)
    if u is None: return []
    r = B.result(f"{out}/ep/{p['id']}/place_g{g}")
    if not r: return None
    if not r["replay_ok"] or not r.get("samples"): return []
    T = B.J(f"{out}/ep/{p['id']}/place_g{g}/think.json"); c = distinct([s and dict(s, sec=x) for s, x in zip(r["samples"], T)], lambda n: n not in SKIP + ("done", "give_up"))[:2]
    return [dict(step={k: s.get(k) for k in FIELDS}, rec=st, u=u, at=r["at"], think=s["sec"]) for _, s in c] if len(c) == 2 else []


def job(out, p, g, j, stage, k):
    d = folder(out, p, g, j, stage, k)
    if j is None: return grasp_job(p, g, d)
    q = places(out, p, g)[j]
    return dict(task=p["task"], seed=p["seed"], world=p["world"], rec=q["rec"], step=q["u"], candidate=q["step"], think=q["think"], out=d)


def outcomes(out, p, g, j, stage, n):
    """[(success, record, replaced)] of runs 0..n-1, or None while one is missing"""
    R = []; at = p["at"] if j is None else places(out, p, g)[j]["at"]
    for k in range(n):
        d = folder(out, p, g, j, stage, k); r, re = B.result(d) if B.done(d) else None, False
        if r and j is not None and not valid(r, at): d += "_again"; r, re = B.result(d) if B.done(d) else None, True      # grasp came out differently: the 4B chose the place anew
        if not r or not valid(r, p["at"] if re else at): return None
        R.append((B.strict(r), r, re))
    return R


def rate(R): return sum(x[0] for x in R) / len(R)


def choose(free, combo, seed):
    """free: success rate of each grasp with the 4B going on; combo: per grasp the rates of its places, or None = no choice there. Equal rates: the grasp with the better mean, then a fixed random order shared by both selections"""
    r = random.Random(seed); tie = [r.random() for _ in free]; u = [[r.random() for _ in range(2)] for _ in free]
    one = max(range(len(free)), key=lambda g: (free[g], tie[g]))
    X = [(q, sum(c) / len(c), tie[g], u[g][j], (g, j)) for g, c in enumerate(combo) if c for j, q in enumerate(c)] + [(free[g], free[g], tie[g], 0, (g, None)) for g, c in enumerate(combo) if not c]
    return (one, None), max(X)[-1]


def select(out, p):
    """(one-stage arm, two-stage arm, free rates, combo rates) or None while selection runs are missing"""
    F, C = [], []
    for g in (0, 1):
        f, q = outcomes(out, p, g, None, "free", FREE), places(out, p, g)
        if f is None or q is None: return None
        c = [outcomes(out, p, g, j, "combo", COMBO) for j in range(len(q))]
        if None in c: return None
        F.append(rate(f)); C.append([rate(x) for x in c] or None)
    return *choose(F, C, p["id"]), F, C


def run(out, stage):
    P = [p for p in B.mine(B.J(f"{out}/points.json")) if two(p)]
    if stage == "free": L = [(p, g, None, k) for p in P for g in (0, 1) for k in range(FREE)]
    elif stage == "combo": L = [(p, g, j, k) for p in P for g in (0, 1) for j in range(len(places(out, p, g) or ())) for k in range(COMBO)]
    elif stage == "fresh": L = [(p, *a, k) for p in P if (s := select(out, p)) for a in dict.fromkeys(((0, None), s[0], s[1])) for k in range(FRESH)]
    elif stage == "place":
        J_ = []
        for p in P:
            for g in (0, 1):
                f = folder(out, p, g, None, "free", 0)
                if B.done(f) and valid(B.result(f), p["at"]):
                    st, u = path(out, p, g)
                    if u is not None: J_.append(dict(task=p["task"], seed=p["seed"], world=p["world"], rec=st, step=u, candidate=None, out=f"{out}/ep/{p['id']}/place_g{g}"))
        B.launch(out, J_); print("place", sum(B.done(j["out"]) for j in J_), "of", len(J_), "finished"); return True
    else: raise ValueError(stage)
    J_ = [job(out, p, g, j, stage, k) for p, g, j, k in L]; B.launch(out, J_)
    A = [grasp_job(p, g, x["out"] + "_again") for (p, g, j, k), x in zip(L, J_) if j is not None and B.done(x["out"]) and not valid(B.result(x["out"]), places(out, p, g)[j]["at"])]
    B.launch(out, A); print(stage, sum(B.done(j["out"]) for j in J_), "of", len(J_), "finished,", len(A), "chosen anew because the grasp came out differently"); return True


# ---------------------------------------------------------------- result
def verdict(m, lo, hi):
    """fixed on 2026-12-26 before any result; points of success rate"""
    return "TRY IN TRAINING" if m >= 5 and lo > 0 else "DROP" if hi < 5 else "NO CONCLUSION"


def head(out):
    P = B.J(f"{out}/points.json"); X, miss, kind, rank = [], {True: collections.Counter(), False: collections.Counter()}, collections.Counter(), collections.Counter(); late, again, same = collections.defaultdict(list), 0, [0, 0]
    for p in P:
        main = p["group"] in MAIN; lost = miss[main]
        if not p["grasps"]: lost["not restored"] += 1; continue
        if not two(p): X.append((p, 0.0, 0.0, 0.0, None)); kind["one grasp"] += main; continue
        s = select(out, p)
        if not s: lost["selection runs missing"] += 1; continue
        one, best, F, C = s; R = {a: outcomes(out, p, *a, "fresh", FRESH) for a in {(0, None), one, best}}
        if None in R.values(): lost["fresh runs missing"] += 1; continue
        q = {a: rate(r) for a, r in R.items()}; n = sum(c is not None for c in C); kind[f"place choice after {n} of 2 grasps"] += main; ch = None
        if n:
            m = [sum(c) / len(c) if c else F[g] for g, c in enumerate(C)]; b = [max(c) if c else F[g] for g, c in enumerate(C)]; ch = best[0] != one[0]
            if main: rank["n"] += 1; rank["chosen"] += ch; rank["reversed"] += (F[0] - F[1]) * (b[0] - b[1]) < 0; rank["noise"] += (F[0] - F[1]) * (m[0] - m[1]) < 0
        X.append((p, q[best] - q[one], q[best] - q[(0, None)], q[one] - q[(0, None)], ch))
        for n_, a in (("two-stage", best), ("one-stage", one), ("recorded", (0, None))): late[n_] += [r["end_reason"] in ("budget", "wall_timeout") for _, r, _ in R[a]]
        again += sum(x[2] for r in R.values() for x in r)
        for g in (0, 1):
            c = [B.code(B.steps_of(folder(out, p, g, None, "free", k))[p["step"]]["result"]) for k in range(FREE)]; same[0] += len(set(c)) == 1; same[1] += 1
    if not X: return print("NOT FINAL: no finished points, lost", dict(miss[True] + miss[False]))
    def show(n, Y):
        if Y: print("%-34s points %3d tasks %3d " % (n, len(Y), len({p["task"] for p, *_ in Y})), "  ".join("%s %+5.1f [%+.1f, %+.1f]" % (t, *(100 * v for v in B.ci_task([(y[0]["task"], y[i]) for y in Y]))) for t, i in (("two - one", 1), ("two - recorded", 2), ("one - recorded", 3))))
    A, X = X, [y for y in X if y[0]["group"] in MAIN]
    if not X: return print("NOT FINAL: no finished main points")
    Z = [y for y in X if two(y[0])]
    show("MAIN: mixed + fail (decides)", X); show("  only points with two grasps", Z)
    print(f"  {len(X) - len(Z)} of {len(X)} main points have one grasp and count as 0: this pulls 'two - one' toward 0. The line above shows it without them; the decision uses all.")
    for g in ("mixed", "fail"): show(g, [y for y in X if y[0]["group"] == g])
    S = [y for y in A if y[0]["group"] == "success"]; show("success (not in the decision)", S); show("  only points with two grasps", [y for y in S if two(y[0])])
    show("a place could be chosen", [y for y in X if y[4] is not None]); show("  another grasp than one-stage", [y for y in X if y[4]]); show("  same grasp, only place chosen", [y for y in X if y[4] is False])
    ci = lambda f: [100 * v for v in B.ci_task([(y[0]["task"], y[1] if f(y) else 0.0) for y in X])]; g, l = ci(lambda y: y[4]), ci(lambda y: not y[4])
    print("two - one over the MAIN points = share of points with another grasp %+.1f [%+.1f, %+.1f] + share of points with the same grasp, only the place chosen %+.1f [%+.1f, %+.1f]" % (*g, *l))
    print("grasp-place interaction:", "the first share is above 0, so the claim is not ruled out (necessary, not sufficient: that share also contains the gain from choosing a place)" if g[1] > 0 else "NO CLAIM (allowed only if the first share is above 0)")
    print("points:", dict(kind), " lost:", dict(miss[True]) or 0, " lost success points:", dict(miss[False]) or 0)
    if rank["n"]: print("order of the two grasps after choosing the place: reversed in %d of %d (%.0f%%), other grasp selected in %d; reversed without choosing the place (chance level) %d" % (rank["reversed"], rank["n"], 100 * rank["reversed"] / rank["n"], rank["chosen"], rank["noise"]))
    print("fresh runs that ran out of time:", {n: f"{sum(v)}/{len(v)}" for n, v in late.items()}, " place chosen anew:", again, f" same grasp gave the same tool result every time: {same[0]}/{same[1]}")
    f = f"{out}/started.txt"; print("simulations started", len(open(f).readlines()) if os.path.exists(f) else 0, "cap", B.CAP)
    m, lo, hi = B.ci_task([(y[0]["task"], y[1]) for y in X]); print("NOT FINAL: runs are missing, no decision" if miss[True] else "DECISION: " + verdict(*(round(100 * v, 6) for v in (m, lo, hi))))
    B.write(f"{out}/result.json", [dict(point=p["id"], task=p["task"], group=p["group"], two_one=a, two_recorded=b, one_recorded=c, other_grasp=d) for p, a, b, c, d in A])


def model(r, n, sp, single, sg=0.2, fresh=FRESH, additive=False):
    """one simulated experiment: [(task, estimated two - one, true two - one, other grasp)]. grasp effect N(0, sg); grasp-place pairs N(0, sp) around it (additive: the same two places for both grasps, no interaction); the 4B plays either place half the time"""
    clip = lambda x: min(1.0, max(0.0, x)); f = lambda p, k: sum(r.random() < p for _ in range(k)) / k; X = []
    for i in range(n):
        if r.random() < single: X.append((i % (n // 2), 0.0, 0.0, False)); continue
        b = r.betavariate(1.5, 1.5); e = [r.gauss(0, sp) for _ in range(2)]; q = [[clip(m + (e[j] if additive else r.gauss(0, sp))) for j in range(2)] for m in (b + r.gauss(0, sg) for _ in range(2))]; free = [sum(c) / 2 for c in q]
        (g1, _), (g, j) = choose([f(x, FREE) for x in free], [[f(x, COMBO) for x in c] for c in q], r.random()); X.append((i % (n // 2), f(q[g][j], fresh) - f(free[g1], fresh), q[g][j] - free[g1], g != g1))
    return X


def power(sims=1000, single=0.45):
    """chance of each verdict for a true two - one (average over the main points, zeros included). 45% of the points have one grasp: 36 of the first 80 on the server"""
    def true(sp): x = model(random.Random(9), 60000, sp, single); return 100 * sum(y[2] for y in x) / len(x)
    print(f"{single:.0%} one grasp, two points per task, selection {2 * FREE} runs per method, {sims} simulated experiments\n points  confirm  true effect  (two grasps only)  sd place  spread  TRY IN TRAINING  NO CONCLUSION  DROP")
    SP = {}
    for goal in (0, 2, 4, 6, 8):
        lo, hi = 0.0, 1.5
        for _ in range(12 if goal else 0): m = (lo + hi) / 2; lo, hi = (m, hi) if true(m) < goal else (lo, m)
        SP[goal] = lo if not goal or abs(true(lo) - goal) < 0.3 else None
    for n, fresh in ((80, 3), (100, 3), (80, 6), (100, 6)):
        for goal, sp in SP.items():
            if sp is None: print(f"{goal:+d} is not reachable in this model"); continue
            r = random.Random(goal); V, E = collections.Counter(), []
            for _ in range(sims): c = [100 * v for v in B.ci_task([x[:2] for x in model(r, n, sp, single, fresh=fresh)])]; V[verdict(*c)] += 1; E.append(c[0])
            a = sum(E) / sims; print("%7d %8d %+12d %+18.1f %9.2f %7.1f %15.0f%% %13.0f%% %4.0f%%" % (n, fresh, goal, goal / (1 - single), sp, (sum((e - a) ** 2 for e in E) / sims) ** 0.5, *(100 * V[k] / sims for k in ("TRY IN TRAINING", "NO CONCLUSION", "DROP"))), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "ep": simulate(B.J(sys.argv[2])); sys.exit()
    c, a = sys.argv[1], [os.path.abspath(x) if i != 1 or sys.argv[1] == "pick" else x for i, x in enumerate(sys.argv[2:])]
    if c == "run" and not run(*a): sys.exit(1)
    if c != "run": dict(pick=pick, head=head, power=power)[c](*a)
