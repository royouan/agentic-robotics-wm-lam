"""What physically happened at each recorded tool call? Recorded episodes are repeated call by call (no language model; SAM3 is needed) and the simulator state is read around every call.
  labels.py pick OUT HEAD90 DIR ...    episodes to repeat (DIR = runs/g90_s0, runs/g90_s1, runs/l90_sig) and the measured calls of HEAD90
  labels.py run  OUT                   simulate (resumable, PART=i/n, PAR at a time, hard cap)
  labels.py make OUT HEAD90            OUT/labels.jsonl, one line per acting call whose repetition agrees with the recording; counts of everything dropped
Only raw facts are stored while simulating (facts.json), so a label can be redefined without simulating again. States 10-39 of the 72 training tasks only."""
import collections, glob, hashlib, json, math, os, random, re, shutil, signal, sys
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, D + "/../branch", D + "/../progress"]
for k, v in dict(BRANCH_CAP="2500", KEEP="1000", KA="2", KB="3", VS_OWN="1", BRANCH_URL="http://none").items(): os.environ.setdefault(k, v)      # the settings of head90.sh
import branch as B, progress as G

B.__file__ = os.path.abspath(__file__)                      # the queue starts "labels.py ep JOB" = simulate() below
PER_TASK, TRIES, TWICE = 45, 4, 48                          # acting calls wanted per task; episodes per state (several, so that different calls are seen in one state); episodes repeated a second time
NOACT = B.LOOK + ("home", "done", "give_up"); MOVE = ("lift", "move", "carry", "twist")
NAMES = ("held", "kept", "closer", "relation", "stays", "new_goal", "helps")
TCP = re.compile(r"tcp \[([-\d.]+), ([-\d.]+), ([-\d.]+)\]")


# ---------------------------------------------------------------- choose
def allowed(task, seed):
    if not 1000 <= int(task) < 1090 or int(task) in B.dev_tasks(): raise ValueError(f"task {task} is not one of the 72 training tasks")
    return B.check_state(seed)


def pick(out, head, *dirs):
    if os.path.exists(out + "/jobs.json"): sys.exit("jobs.json exists: the choice stays as it is")
    S = collections.defaultdict(lambda: collections.defaultdict(list)); no = collections.Counter()
    for d in dirs:
        F = sorted(glob.glob(d + "/roll/*/e*/t*_s*/result.json") + glob.glob(d + "/r[0-9]*/t*_s*/result.json"))
        if not F: sys.exit(f"no recorded episodes in {d}")
        for f in F:
            x = os.path.dirname(f); t, s = os.path.basename(x)[1:].split("_s")
            if int(t) in B.dev_tasks(): no["development task"] += 1; continue
            allowed(t, s)
            if B.J(f).get("infra_error") or not os.path.exists(x + "/rec.jsonl"): no["server error or no recorded tokens"] += 1; continue
            S[t][os.path.dirname(os.path.dirname(x)), s].append(x)
    P, n = [], collections.Counter()
    for t in sorted(S):                                     # drawn without looking at how an episode ended
        g = random.Random("physics" + t); K = sorted(S[t]); g.shuffle(K)
        for k in K:
            if n[t] >= PER_TASK: break
            for x in g.sample(S[t][k], min(TRIES, len(S[t][k]))): n[t] += sum(s["call"]["name"] not in NOACT for s in B.steps_of(x)); P.append(dict(id=f"ep{len(P)}", dir=x, task=t, seed=int(k[1])))
    H = []
    for p in B.ready(head):
        allowed(p["task"], p["seed"]); H += [dict(id=f"{p['id']}_c{i}", dir=p["base"], task=p["task"], seed=p["seed"], point=p["id"], cand=i, step=p["step"]) for i in range(len(p["cands"]))]
    m = len(P); P += [dict(p, id=p["id"] + "_b") for p in random.Random(1).sample(P, min(TWICE, m))]
    B.write(out + "/jobs.json", P + H); v = sorted(n.values())
    print(m, "episodes,", len(P) - m, "of them twice;", sum(v), "acting calls,", len(v), "tasks, calls per task", v[0], "-", v[-1], "; measured calls of head90", len(H), "; left out", dict(no), "; cap", B.CAP)


def cands(head): return {p["id"]: p for p in B.ready(head)}


def job(out, p, C):
    rec = B.steps_of(p["dir"])
    if "cand" in p: t = p["step"]; rec = rec[:t] + [dict(C[p["point"]]["cands"][p["cand"]]["step"], obs_text=rec[t]["obs_text"], image=rec[t]["image"])]
    return dict(task=p["task"], seed=allowed(p["task"], p["seed"]), world=1, rec=rec, step=None, candidate=None, imgs=p["dir"] + "/img", out=f"{out}/ep/{p['id']}")


# ---------------------------------------------------------------- one episode (own process, server)
def later(E):
    """object positions one second after the call, simulated in a copy of this process, so that the episode itself is not touched"""
    r, w = os.pipe(); pid = os.fork()
    if not pid:
        try: signal.alarm(60); E._wait(); E._wait(); os.write(w, json.dumps(B.poses(E)).encode())      # _wait = 10 steps at 20 Hz
        finally: os._exit(0)
    os.close(w); x = b""
    while c := os.read(r, 65536): x += c
    os.close(r); os.waitpid(pid, 0); return json.loads(x) if x else None


def watch(A, H, f):
    """facts around every call of the planner"""
    E = A.E; e = E.env.env; call0, grip0, depth, opened = H.call, E._set_gripper, [0], []; start = G.drawers(e); box = lambda o: None if o is None else [[float(x) for x in o[k]] for k in ("min", "max")]
    R = dict(objects=list(e.objects_dict), tz=float(A.tz), start=[G.snapshot(e, start), B.poses(E)], dirs={w: [float(x) for x in H._dir(w)] for w in ("left", "right", "front", "back")}, calls=[]); state = [R["start"]]
    def grip(v):
        n = grip0(v)
        if v > 0.5: opened.append(B.poses(E))
        return n
    def call(name, args):
        if depth[0]: return call0(name, args)
        n = [args[k] for k in ("object", "ref") if isinstance(args.get(k), str)]; seen = {x: box(A.cache.get(x)) for x in n}; opened.clear(); depth[0] = 1; r = {"code": "ERROR"}
        try: r = call0(name, args); return r
        finally:
            depth[0] = 0; a = state[0]; b = [G.snapshot(e, start), B.poses(E)] if name not in B.LOOK else a; state[0] = b
            gone = [x for x in a[0]["held"] if x not in b[0]["held"]]
            R["calls"].append(json.loads(json.dumps(dict(name=name, args=args, result=r, after=b, box={x: seen[x] or box(A.first.get(x)) for x in n}, opened=opened[0] if opened else None, later=later(E) if gone else None, tcp=A.hand_pose()[:3]), default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))); B.write(f, R)
    E._set_gripper, H.call = grip, call; B.write(f, R)


def simulate(j):
    P = B.load(); make, d = P._make_harness, j["out"]
    def harness(A, *a): H = make(A, *a); watch(A, H, d + "/facts.json"); return H
    P._make_harness = harness; sha = lambda f: hashlib.sha1(open(f, "rb").read()).hexdigest() if os.path.exists(f) else None
    try:
        B.simulate(j); R = B.J(d + "/facts.json")
        R["same"] = [sha(f"{d}/img/{k:03d}.jpg") == sha(f"{j['imgs']}/{s['image']}") for k, s in enumerate(j["rec"])]; B.write(d + "/facts.json", R); shutil.rmtree(d + "/img")
    except BaseException:
        if os.path.exists(d + "/result.json"): os.remove(d + "/result.json")
        raise
    finally: P._make_harness = make


def run(out, head):
    C = cands(head); J = [job(out, p, C) for p in B.mine(B.J(out + "/jobs.json"))]; B.launch(out, J); n = sum(B.done(j["out"]) for j in J); print(n, "of", len(J), "finished")


# ---------------------------------------------------------------- does the repetition agree with the recording?
def near(a, b, k=""):
    """positions (m) and motions (cm) in two tool results differ by at most 0.5 cm"""
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(near(a[x], b[x], k if k == "object_motion_cm" else x) for x in a)
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(near(x, y, k) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool): return abs(a - b) <= (B.MAX_CM + 1e-6 if k == "object_motion_cm" or k.endswith("_cm") else B.MAX_CM / 100 + 1e-6 if k in ("center", "object_now", "tcp") else 1e9)
    return True


def agree(rec, F, last=None):
    """number of leading calls that agree, and why the next one does not. The recording holds no true object positions: compared are result codes, every position and motion in the results, and the gripper position the 4B was shown"""
    for t, s in enumerate(rec):
        if t >= len(F["calls"]): return t, "not repeated"
        c = F["calls"][t]; r = s.get("result") if last is None or t < len(rec) - 1 else last
        if s.get("t_end", 0) >= 449: return t, "cut by the time limit when recorded"
        if B.code(r) != B.code(c["result"]): return t, "other tool result"
        if not near(r, c["result"]): return t, "positions differ"
        m = TCP.search(rec[t + 1]["obs_text"]) if t + 1 < len(rec) else None
        if m and not near([float(x) for x in m.groups()], c["tcp"], "tcp"): return t, "gripper elsewhere"
    return len(rec), None


# ---------------------------------------------------------------- labels
def target(c, name, F, pos):
    """the movable object whose true position is nearest to where the cameras saw `name` (6 cm); "fixed" if none is near; None if it was never seen"""
    b = c["box"].get(name)
    if not b: return None
    m = [(x + y) / 2 for x, y in zip(*b)]; d = {o: math.dist(m[:2], pos[o][:2]) for o in F["objects"]}; o = min(d, key=d.get, default=None); return o if o and d[o] <= 0.06 else "fixed"


def relation(a, p, b, dirs):
    """is the object (true position p, table frame) where the call asked for it? b = box of the reference as the cameras saw it"""
    if a.get("ref", "table") == "table": return a.get("xy") is not None and math.dist(p[:2], a["xy"][:2]) <= 0.03
    r = str(a.get("relation", "near")).lower().replace(" ", "_"); lo, hi = b; inside = all(lo[i] <= p[i] <= hi[i] for i in (0, 1))
    if r in ("in", "into", "inside"): return inside and p[2] < hi[2] + 0.03
    if r in ("on", "onto", "on_top_of"): return inside and p[2] > hi[2] - 0.02
    if inside or math.hypot(*(max(lo[i] - p[i], 0, p[i] - hi[i]) for i in (0, 1))) > float(a.get("gap_cm", 3)) / 100 + 0.08: return False
    w = {"left_of": "left", "right_of": "right", "front_of": "front", "in_front_of": "front", "behind": "back"}.get(r)
    if not w: return True
    v, q = dirs[w], [p[i] - (lo[i] + hi[i]) / 2 for i in (0, 1)]; along = q[0] * v[0] + q[1] * v[1]; return along > 0 and along >= abs(q[0] * v[1] - q[1] * v[0])


def label(F, t):
    """{name: 0 / 1 / None}, raw numbers, and what went wrong although the tool said OK"""
    c = F["calls"][t]; (a, pa), (b, pb) = F["calls"][t - 1]["after"] if t else F["start"], c["after"]; s0 = F["start"][0]; n, x, r = c["name"], c["args"], c["result"]; L = dict.fromkeys(NAMES); had = [o for o in a["held"] if o in F["objects"]]; o = had[0] if had else None; free = o and o not in b["held"]
    if n == "grasp" and r.get("code") != "BUSY":
        w = target(c, x.get("object"), F, pa); L["held"] = (0 if not b["held"] else None) if w is None else any(h not in F["objects"] for h in b["held"]) if w == "fixed" else w in b["held"]
    if n in MOVE and o: L["kept"] = o in b["held"]
    d = [g["cm"] - h["cm"] for g, h in zip(a["goals"], b["goals"]) if "cm" in g and not g["ok"]]
    if n in MOVE + ("place", "push") and d: L["closer"] = max(d) >= 2
    if n == "place":
        ref = x.get("ref", "table"); bx = c["box"].get(ref)
        if not o or r.get("code") == "ERROR" or not free: L["relation"] = 0
        elif ref == "table" or bx: L["relation"] = relation(x, [pb[o][0], pb[o][1], pb[o][2] - F["tz"]], bx, F["dirs"])
    if n in ("place", "release") and free and c["opened"] and c["later"]: L["stays"] = math.dist(c["opened"][o][:2], c["later"][o][:2]) <= 0.02
    new = sum(h["ok"] and not g["ok"] for g, h in zip(a["goals"], b["goals"])); up = G.phi(b, s0) - G.phi(a, s0); L["new_goal"] = new > 0; L["helps"] = up > G.EPS
    L = {k: None if v is None else int(v) for k, v in L.items()}; ok = r.get("code") == "OK" and r.get("ok") is not False; w = G.suspicious(dict(name=n, arguments=x), r, a, b, s0)
    return L, dict(goals_new=new, goals_undone=sum(g["ok"] and not h["ok"] for g, h in zip(a["goals"], b["goals"])), cm_closer=round(max(d), 2) if d else None, progress=round(up, 4)), ([k for k in ("held", "kept", "relation", "stays") if L[k] == 0] + ([w] if w else [])) if ok else None


def last_line(d, k):
    L = [i for i, l in enumerate(open(d + "/rec.jsonl")) if json.loads(l)["k"] == k]; return [d, L[-1]] if L else None


def make(out, head):
    C = cands(head); X, no, why, fake = [], collections.Counter(), collections.Counter(), collections.Counter(); twice = [0, 0, 0.0]; same = [0, 0]
    for p in B.J(out + "/jobs.json"):
        d = f"{out}/ep/{p['id']}"; act = 1 if "cand" in p else sum(s["call"]["name"] not in NOACT for s in B.steps_of(p["dir"]))
        if p["id"].endswith("_b"):
            f = d[:-2]
            if B.done(d) and B.done(f):
                U, V = B.J(d + "/facts.json")["calls"], B.J(f + "/facts.json")["calls"]; cm = max([B.dist_cm(u["after"][1], v["after"][1]) for u, v in zip(U, V)], default=0); twice[0] += len(U) == len(V) and cm <= B.MAX_CM; twice[1] += 1; twice[2] = max(twice[2], cm)
            continue
        if not B.done(d): no["no finished repetition"] += act; continue
        F = B.J(d + "/facts.json"); j = job(out, p, C); rec = j["rec"]; last = None
        if "cand" in p:
            q = C[p["point"]]; A, bb = ([int(v) for v in B.tries(head, q, p["cand"], s)[0]] for s in "AB"); e = next((f for f in sorted(glob.glob(f"{head}/ep/{p['point']}/A_c{p['cand']}_*")) if B.done(f)), None)
            if not e: no["head90 run missing"] += 1; continue
            last = B.steps_of(e)[p["step"]]["result"]
        n, w = agree(rec, F, last); same[0] += sum(F["same"]); same[1] += len(F["same"])
        for t, s in enumerate(rec):
            if s["call"]["name"] in NOACT and "cand" not in p or "cand" in p and t < len(rec) - 1: continue
            if t >= n: no["repetition differs"] += 1; why[w] += 1; continue
            L, raw, bad = label(F, t); before = (F["calls"][t - 1]["after"] if t else F["start"])[1]
            r = dict(id=f"{p['id']}_k{t}", task=p["task"], seed=p["seed"], k=s.get("k", t) if "cand" not in p else B.steps_of(p["dir"])[t]["k"], call=s["call"], obs=s["obs_text"], state=hashlib.sha1(json.dumps([p["task"], p["seed"], [B.canon(z["call"]) for z in rec[:t]], [[k, [round(200 * u) for u in v]] for k, v in sorted(before.items())]]).encode()).hexdigest()[:12],
                     tokens=s.get("rec") if "cand" in p else last_line(p["dir"], s["k"]), labels=L, **raw, tool_ok=bad is not None, ok_but=bad or [])
            if "cand" in p: r.update(point=p["point"], cand=p["cand"], A=A, B=bb, tokens=q["cands"][p["cand"]]["step"].get("rec"))
            if not r["tokens"]: no["no recorded tokens"] += 1; continue
            X.append(r); fake.update(set(r["ok_but"]) if "cand" not in p else [])
    with open(out + "/labels.jsonl", "w") as f: [f.write(json.dumps(x) + "\n") for x in X]
    T = [x for x in X if "point" not in x]; per = collections.Counter(x["task"] for x in T); assert not {int(x["task"]) for x in X} & B.dev_tasks()
    print(len(T), "calls of", len(per), "tasks,", min(per.values(), default=0), "-", max(per.values(), default=0), "per task;", len(X) - len(T), "measured calls of head90; dropped", dict(no), "because of", dict(why))
    print("the tool said OK but it failed:", sum(bool(x["ok_but"]) for x in T), "of", sum(x["tool_ok"] for x in T), dict(fake)); print("label: calls, share of 1:", {k: (len(v), round(sum(v) / len(v), 2)) for k in NAMES if (v := [x["labels"][k] for x in T if x["labels"][k] is not None])})
    print(f"repeated twice with the same true positions (0.5 cm): {twice[0]}/{twice[1]}, largest difference {twice[2]:.3f} cm; images identical to the recording {same[0]}/{same[1]}")
    print("WARNING: more than 10% of the calls were dropped" if sum(no.values()) > 0.1 * (len(X) + sum(no.values())) else "dropping is below 10%")


if __name__ == "__main__":
    c, a = sys.argv[1], [os.path.abspath(x) for x in sys.argv[2:]]
    if c == "ep": simulate(B.J(a[0]))
    else: dict(pick=pick, run=run, make=make)[c](*a)
