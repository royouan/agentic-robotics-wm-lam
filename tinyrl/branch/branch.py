"""Which tool call at one decision point leads to success? Training states 10-39 only; the simulator is rewound for training data, never at test time.
  branch.py pick  SIGNAL_DIR OUT       decision points in states with both outcomes, and the episodes of the fidelity check
  branch.py run   OUT fid|probe|A|B    simulate (resumable, hard cap on started simulations)
  branch.py table OUT                  OUT/calls.jsonl, one line per point and call, and the go / stop decision
  branch.py export OUT                 OUT/pairs.jsonl (preference pairs), OUT/weights.jsonl (per-decision advantages)
  branch.py power                      chance of "go" for assumed effect sizes (no simulator)
Return to a decision point = seed the scene randomness (the "world"), reset, repeat the recorded calls with the recorded clock (planner.Branch)."""
import collections, fcntl, glob, hashlib, json, math, os, random, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LO, HI, CAP = 10, 39, int(os.environ.get("BRANCH_CAP", 600))           # allowed initial states; started simulations in total
E = lambda k, d: int(os.environ.get(k, d))
POINTS, KEEP, CALLS, KA, KB, SAMPLES = 40, E("KEEP", 24), 3, E("KA", 4), E("KB", 4), 8              # probed points, points used, calls per point, tries in stage A / B, sampled calls
MAX_CM, GO = 0.5, 0.10                                                 # object displacement allowed at the decision point; effect needed for "go"
VS_OWN = bool(os.environ.get("VS_OWN"))                                # stage B: selected call against the recorded one (else best against worst)
PART = [int(x) for x in os.environ.get("PART", "0/1").split("/")]      # this process takes points i, i+n, ... so several GPUs can share one folder
DONE = ("model_done", "done_after_rejections")
LOOK = ("locate", "inspect", "verify")
J = lambda f: json.loads(Path(f).read_text())
TIME = re.compile(r"Time used: (\d+)/")


def check_state(s):
    if not LO <= int(s) <= HI:
        raise ValueError(f"initial state {s} refused: training may use {LO}-{HI} only")
    return int(s)


def strict(r):
    return bool(r["success"] and r["end_reason"] in DONE)


def canon(c):
    """calls that differ only in case or in digits below 1 cm / 0.01 are the same call"""
    def f(v):
        if isinstance(v, dict): return {k: f(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [f(x) for x in v]
        if isinstance(v, (int, float)) and not isinstance(v, bool): return round(float(v), 2)
        return v.strip().lower() if isinstance(v, str) else v
    return json.dumps([c["name"], f(c.get("arguments") or {})], sort_keys=True)


def code(r):
    r = r or {}
    return r.get("code"), r.get("ok"), r.get("all_pass")


def steps_of(d):
    return [s for s in J(f"{d}/episode.json")["steps"] if s.get("call")]


def write(f, x):
    Path(f).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{f}.tmp").write_text(json.dumps(x, default=float))
    os.replace(f"{f}.tmp", f)


# ---------------------------------------------------------------- choose
def by_state(sig):
    g = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{sig}/r*/t*_s*/result.json")):
        s = int(f.split("/")[-2].split("_s")[1])
        check_state(s)
        r = J(f)
        if not r.get("infra_error"): g[f.split("/")[-2]].append((os.path.dirname(f), strict(r)))
    return g


def decision_steps(st):
    """first call that acts on the world; and the decision right after the first failed tool result (else the last acting call)"""
    act = [i for i, s in enumerate(st) if s["call"]["name"] not in LOOK + ("done", "give_up")]
    if not act: return []
    bad = [i + 1 for i, s in enumerate(st[:-1]) if (s.get("result") or {}).get("ok") is False or (s.get("result") or {}).get("all_pass") is False]
    late = [i for i in bad[:1] + act[-1:] if i > act[0] and i <= 20 and int(TIME.search(st[i]["obs_text"]).group(1)) <= 225]
    return [act[0]] + late[:1]


def pick(sig, out):
    g = by_state(sig); rank = [[], []]; mixed = [k for k, v in sorted(g.items()) if 0 < sum(o for _, o in v) < len(v)]
    random.Random(0).shuffle(mixed)
    for k in mixed:
        base = next(d for d, o in g[k] if not o); st = steps_of(base)      # the failed attempt is the one to repair
        for j, t in enumerate(decision_steps(st)):
            pre = [canon(s["call"]) for s in st[:t]]; sib = []
            for d, _ in g[k]:
                x = steps_of(d)
                if len(x) > t and [canon(s["call"]) for s in x[:t]] == pre: sib.append(d)
            rank[j].append(dict(id=f"{k}_k{t}", state=k, task=k[1:].split("_s")[0], seed=check_state(k.split("_s")[1]), step=t, base=base, siblings=sib))
    P = (rank[0] + rank[1])[:POINTS]
    fid = []
    for obj in (True, False):                                            # object suite: fixtures do not move between resets, so the recording itself must come back
        E = [d for k, v in sorted(g.items()) if (50 <= int(k[1:].split("_s")[0]) < 100) == obj for d, _ in v[:1] if J(d + "/result.json")["end_reason"] == "model_done"]
        fid += [dict(id=Path(d).name, dir=d, object_suite=obj) for d in random.Random(1).sample(E, min(6, len(E)))]
    write(f"{out}/points.json", P); write(f"{out}/fid.json", fid)
    print(len(g), "states,", len(mixed), "with both outcomes,", len(P), "decision points,", len(fid), "fidelity episodes")


def dev_tasks():
    """18 of the 90 LIBERO-90 tasks, fixed before any method was compared: never used for training or branching"""
    return set(random.Random(90).sample(range(1000, 1090), 18))


def pick_head(sig, out, n=(120, 80, 30), diag=50):
    """one attempt per state is held out as the recorded one; the state is classified by the OTHER attempts only, so its class says nothing about the held-out call"""
    K = {"mixed": [], "fail": [], "success": []}; N = collections.Counter(); dev = dev_tasks()
    for k, v in sorted(by_state(sig).items()):
        if len(v) < 4 or int(k[1:].split("_s")[0]) in dev: continue
        g = random.Random(k); base = g.choice(v)[0]; o = [x for d, x in v if d != base]; c = "fail" if not any(o) else "success" if all(o) else "mixed"; N[c] += 1
        st = steps_of(base); T = [i for i, s in enumerate(st) if s["call"]["name"] not in LOOK + ("home", "done", "give_up") and i <= 20 and int(TIME.search(s["obs_text"]).group(1)) <= 225]
        j = g.randint(1, 4)
        for t in T[:1] + T[j:j + 1]:      # the first acting call and acting call number j, drawn before looking: a random one of the calls that happened would favour attempts that ended soon
            K[c].append(dict(id=f"{k}_k{t}", state=k, task=k[1:].split("_s")[0], seed=check_state(k.split("_s")[1]), step=t, base=base, siblings=[base], group=c, tool=st[t]["call"]["name"]))      # alternatives come from fresh samples only
    P = [p for (c, L), m in zip(K.items(), n) for p in random.Random(c).sample(L, min(m, len(L)))]
    H = [p for p in P if p["group"] != "success"]
    for p in random.Random(3).sample(H, min(diag, len(H))): p["diag"] = True      # 6 selection runs and fresh runs of every call
    random.Random(2).shuffle(P); write(f"{out}/groups.json", dict(N)); write(f"{out}/points.json", P)
    print("dev tasks", sorted(dev)); print("states", dict(N)); print(len(P), "points", {c: sum(p["group"] == c for p in P) for c in K}, "diagnostic", sum(bool(p.get("diag")) for p in P), dict(collections.Counter(p["tool"] for p in P)), len({p["task"] for p in P}), "tasks")


def ci_task(X):
    """X: (task, difference). mean over points, whole tasks resampled"""
    g = collections.defaultdict(list); [g[t].append(d) for t, d in X]; G = list(g.values()); r = random.Random(0); B = []
    for _ in range(2000): Y = [d for c in r.choices(G, k=len(G)) for d in c]; B.append(sum(Y) / len(Y))
    B.sort(); return sum(d for _, d in X) / len(X), B[50], B[1949]


def head(out):
    """selected - recorded call on fresh runs. 0 by definition if the recorded call was selected or the 4B offered no other call; lost points are counted, not scored"""
    G = collections.defaultdict(list); C = collections.defaultdict(list); W = [0, 0]; none = collections.Counter(); sel = collections.Counter(); P = J(f"{out}/points.json"); R = {p["id"]: p for p in ready(out)}
    for p in P:
        d = 0.0
        if p["id"] not in R:
            r = [x for w in (1, 2) if (x := result(f"{out}/ep/{p['id']}/probe{w}")) and x["replay_ok"] and x.get("samples")]
            if not r: none["not restored"] += 1; continue
            sel["only one call"] += 1
        else:
            p = R[p["id"]]; f = finalists(out, p)
            if not f or any(len(tries(out, p, i, "A")[0]) < KA for i in range(len(p["cands"]))): none["selection runs missing"] += 1; continue
            if len(f) == 2:
                a, b = tries(out, p, f[0], "B")[0], tries(out, p, 0, "B")[0]
                if len(a) < KB or len(b) < KB: none["fresh runs missing"] += 1; continue
                d = sum(a) / len(a) - sum(b) / len(b); C[p["group"]].append((p["task"], d)); C["all"].append((p["task"], d))
            sel["other call" if len(f) == 2 else "recorded call"] += 1
            for i in range(len(p["cands"])):
                v = tries(out, p, i, "A")[0] + tries(out, p, i, "B")[0]
                for x in range(len(v)):
                    for y in range(x): W[0] += v[x] != v[y]; W[1] += 1
        for g in (p["group"], "tool " + p["tool"], "all points") + (("mixed and fail",) if p["group"] != "success" else ()): G[g].append((p["task"], d))
    show = lambda n, X: print("%-22s points %3d tasks %3d  selected - recorded %+5.1f [%+.1f, %+.1f]" % (n, len(X), len({t for t, _ in X}), *(100 * x for x in ci_task(X))))
    for g, X in G.items(): show(g, X)
    for g, X in C.items(): show("if other, " + g, X)
    N = J(f"{out}/groups.json"); S = {c: sum(d for _, d in G[c]) / len(G[c]) for c in N if G.get(c)}
    print(f"weighted by how common the states are: {100 * sum(N[c] * S[c] for c in S) / max(1, sum(N[c] for c in S)):+.1f}   selected", dict(sel), "lost", dict(none), "NOT FINAL" if sum(none.values()) > 0.1 * len(P) else "")
    print(f"same call repeated: outcome differs in {W[0]} of {W[1]} pairs")
    D = [p for p in R.values() if p.get("diag")]                               # does a larger selection budget find more?
    for k in (1, 2, 4, 6):
        X = []
        for p in D:
            f = finalists(out, p, k); B = [tries(out, p, i, "B")[0] for i in range(len(p["cands"]))]
            if f and all(len(b) >= KB for b in B) and all(len(tries(out, p, i, "A")[0]) >= 6 for i in range(len(B))): X.append((p["task"], sum(B[f[0]]) / len(B[f[0]]) - sum(B[0]) / len(B[0])))
        if X: show(f"diagnostic, {k} runs", X)


def pick_fid(sig, out, n=12):
    """finished episodes recorded on this server with SCENE_SEED: the scene is fixed, so each must come back as recorded"""
    E = []
    for k, v in sorted(by_state(sig).items()):
        E += [d for d, _ in v if J(d + "/result.json")["end_reason"] == "model_done"][:1]
    E = random.Random(1).sample(E, min(n, len(E))); write(f"{out}/fid.json", [dict(id=Path(d).name, dir=d, object_suite=True) for d in E]); print(len(E), "fidelity episodes")


# ---------------------------------------------------------------- one simulation (own process, server)
class Stop(BaseException):
    """leaves run_loop: its handlers catch Exception only"""


class NoHook:
    detail, applied = {}, False
    def before(self, name, args): return None
    def after(self, name, args, res): pass


def load():
    os.environ["HARNESS_BENCH"] = "libero"
    sys.path.insert(0, os.environ["REPO_DIR"] + "/harness")
    import paths; paths.use("single_arm")
    import planner as P
    P.XML_CALLS = True
    return P


def poses(env):
    """true positions (m) of all objects and fixtures and the gripper: for the fidelity record only, never shown to the planner"""
    p = {k: [float(x) for x in v] for k, v in env.object_positions_base().items()}
    p["_gripper"] = [float(x) for x in env._native_tcp()[0]] + [float(env._opening()) * 0.08]
    return p


def dist_cm(a, b):
    return 1e9 if a.keys() != b.keys() else 100 * max(math.dist(a[k], b[k]) for k in a)


def request(D, msgs):
    """the request run_loop sends: images of the last keep_turns turns only"""
    req, seen = [], 0
    for m in reversed(msgs):
        if isinstance(m["content"], list):
            seen += 1
            m = {"role": m["role"], "content": [D.encode(c) if c["type"] == "image_url" else c for c in m["content"] if c["type"] == "text" or seen <= D.keep_turns]}
        req.append(m)
    return req[::-1]


def simulate(job):
    """job: task, seed, world, rec (recorded steps), step (decision point or None), candidate (step dict or None = probe), out"""
    seed = check_state(job["seed"]); P = load()
    import numpy as np
    from env_libero import LiberoEnv
    out, t = Path(job["out"]), job["step"]; url, model = os.environ["BRANCH_URL"], os.environ.get("MODEL", "qwen")
    env = LiberoEnv(str(job["task"]), seed)
    random.seed(job["world"])
    if not os.environ.get("SCENE_SEED"): np.random.seed(job["world"])     # with SCENE_SEED the environment was seeded when it was built, exactly as in the recording               # LiberoDriver resets the scene: fixture positions come from np.random and are not part of the saved initial state
    D = P.LiberoDriver(env, out); F = P.gen_flags(os.environ.get("HARNESS_GEN", P.GEN_DEFAULT), "libero")
    D.system += P._system_addendum("libero", F); H = P._make_harness(D.A, P.libero_profile(), F)
    n, hold, got, trail, call0, text0 = [0], {}, {}, [], H.call, D.budget_text
    def budget_text(el, S): hold["S"] = S; return text0(el, S)
    def call(name, args):
        k = n[0]; n[0] += 1
        if k == t:
            S = hold["S"]; msgs = S["msgs"][:-1]                          # without the call that is about to run
            got.update(poses=poses(env), text=hashlib.sha1(json.dumps([m["content"] if isinstance(m["content"], str) else [c["text"] for c in m["content"] if c["type"] == "text"] for m in msgs]).encode()).hexdigest(),
                       image=hashlib.sha1((out / "img" / f"{t:03d}.jpg").read_bytes()).hexdigest(), codes=[code(s["result"]) for s in S["steps"]])
            if job["candidate"] is None: got["req"] = request(D, msgs); raise Stop
        r = call0(name, args)
        if t is None: trail.append(poses(env))
        return r
    D.budget_text, H.call = budget_text, call
    rec = job["rec"] if t is None else job["rec"][:t] + [dict(job["candidate"] or job["rec"][t], obs_text=job["rec"][t]["obs_text"])]
    if t is None:
        def chat(*a): raise Stop
        P.chat = chat
    S = None
    try: S = P.run_loop(D, H, url, model, 1, 4096, branch=P.Branch(rec, len(rec) - 1, NoHook(), code))
    except Stop: pass
    res = dict(task=job["task"], seed=seed, world=job["world"], replay_ok=S["replay_ok"] if S else [list(c) for c in got.get("codes", [])] == [list(code(s["result"])) for s in rec[:t or 0]], at={k: v for k, v in got.items() if k != "req"})
    if S: res.update(success=bool(D.A.success()), end_reason=S["end"], calls=S["n_actions"], seconds=S["seconds"], infra_error=S.get("infra_error"), diverged_at=S.get("diverged_at"))
    if S: write(out / "episode.json", dict(res, system=D.system, steps=json.loads(json.dumps(S["steps"], default=P.jdefault))))
    if t is None: res.update(success=bool(D.A.success()), trail=trail, codes=[code(s["result"]) for s in (S["steps"] if S else hold["S"]["steps"]) if s.get("result") is not None], images=[hashlib.sha1(p.read_bytes()).hexdigest() for p in sorted((out / "img").glob("[0-9][0-9][0-9].jpg"))])
    if "req" in got and res["replay_ok"]: res["samples"] = sample(P, D, got["req"], url, model, t)
    write(out / "result.json", res)
    env.close_episode()


def sample(P, D, req, url, model, t):
    out = []
    for i in range(SAMPLES):
        text, rc, _, fin = P.chat(url, {"model": model, "messages": req, **P.ROLL_SAMPLING, "temperature": P.ROLL_T, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": True}}, 600)
        P._record(D.folder, t, i, req, P.chat.last)                       # rec.jsonl line i = sample i: tokens, log-probabilities, images
        try: think, name, args = P.parse(text)
        except Exception: out.append(None); continue                      # unreadable reply: no call to try
        out.append(dict(raw=text, reasoning=rc, think=think or rc or "", finish_reason=fin, call=dict(name=name, arguments=args), rec=[str(D.folder), i]))
    return out


# ---------------------------------------------------------------- queue
def start(out):
    """counts every started simulation, also failed ones; refuses to pass the cap"""
    with open(f"{out}/started.txt", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX); f.seek(0)
        if len(f.readlines()) >= CAP: return False
        f.write("1\n"); return True


def done(d):
    """finished; a run cut by a planner server error is run again"""
    r = result(d); return bool(r) and not r.get("infra_error")


def launch(out, jobs, tries=2):
    """jobs without a result; shuffled so that the calls of one point run at the same time under the same load"""
    jobs = [j for j in jobs if not done(j["out"])]; random.Random(0).shuffle(jobs)
    def one(j):
        for _ in range(tries):
            if done(j["out"]): return
            if not start(out): print("CAP reached", CAP, flush=True); return
            subprocess.run(["rm", "-f", j["out"] + "/rec.jsonl"])        # partial recording of a crashed try
            write(j["out"] + "/job.json", j)
            with open(j["out"] + "/log.txt", "a") as l: subprocess.run([sys.executable, "-u", __file__, "ep", j["out"] + "/job.json"], stdout=l, stderr=l)
    with ThreadPoolExecutor(int(os.environ.get("PAR", 12))) as ex: list(ex.map(one, jobs))


def result(d):
    return J(d + "/result.json") if os.path.exists(d + "/result.json") else None


def job(p, world, cand, d):
    return dict(task=p["task"], seed=p["seed"], world=world, rec=steps_of(p["base"])[:p["step"] + 1], step=p["step"], candidate=cand, out=d)


def candidates(p, probe):
    """the CALLS most frequent distinct calls among fresh samples and recorded attempts with the same calls before; the recorded failed call is always one of them"""
    g = {}
    for s in probe["samples"]:
        if s: g.setdefault(canon(s["call"]), []).append(dict(s, source="sampled"))
    for d in p["siblings"]:
        s = steps_of(d)[p["step"]]
        L = [i for i, l in enumerate(open(d + "/rec.jsonl")) if json.loads(l)["k"] == s["k"]] if os.path.exists(d + "/rec.jsonl") else []
        g.setdefault(canon(s["call"]), []).append(dict({k: s.get(k) for k in ("raw", "reasoning", "think", "finish_reason", "call")}, rec=[d, L[-1]] if L else None, source="recorded"))
    own = canon(steps_of(p["base"])[p["step"]]["call"]); top = sorted(g, key=lambda c: (c != own, -len(g[c]), c))[:CALLS]
    return [dict(key=c, step=g[c][0], sampled=sum(x["source"] == "sampled" for x in g[c]), recorded=sum(x["source"] == "recorded" for x in g[c])) for c in top]


def mine(P):
    return P[PART[0]::PART[1]]


def ready(out, part=False):
    """points whose recorded calls came back in one of two worlds and that have at least two distinct calls"""
    R = []
    for p in mine(J(f"{out}/points.json")) if part else J(f"{out}/points.json"):
        for w in (1, 2):
            r = result(f"{out}/ep/{p['id']}/probe{w}")
            if r and r["replay_ok"] and r.get("samples"):
                c = candidates(p, r)
                if len(c) > 1: R.append(dict(p, world=w, at=r["at"], cands=c))
                break
    return R[:KEEP]


def tries(out, p, i, stage):
    """[success, ...] of the valid continuations, and the records of all"""
    R = [r for d in sorted(glob.glob(f"{out}/ep/{p['id']}/{stage}_c{i}_*")) if (r := result(d))]
    for r in R:
        r["cm"] = dist_cm(r["at"]["poses"], p["at"]["poses"]) if r["at"] else None
        r["valid"] = bool(r["replay_ok"] and r["cm"] is not None and r["cm"] <= MAX_CM and not r["infra_error"])
    return [strict(r) for r in R if r["valid"]], R


def finalists(out, p, k=None):
    """best and worst call of stage A; equal rates are broken at random. Stage B repeats both with new episodes, so choosing on luck cannot create an effect"""
    g = random.Random(p["id"]); q = []
    for i in range(len(p["cands"])):
        v = tries(out, p, i, "A")[0][:k or (KA if VS_OWN else None)]
        if v: q.append((sum(v) / len(v), g.random(), i))
    if VS_OWN: return ((max(q)[2], 0) if max(q)[2] != 0 else (0,)) if len(q) > 1 and any(i == 0 for _, _, i in q) else None      # call 0 is the recorded one; nothing to confirm if it is also the selected one
    return (max(q)[2], min(q)[2]) if len(q) > 1 else None


def run(out, stage):
    if stage == "fid":
        launch(out, [dict(task=Path(e["dir"]).name[1:].split("_s")[0], seed=check_state(e["dir"].split("_s")[-1]), world=1, rec=steps_of(e["dir"]), step=None, candidate=None, out=f"{out}/ep/fid/{e['id']}_{r}") for e in J(f"{out}/fid.json") for r in "ab"])
        return fidelity(out)
    if stage == "probe":
        P = mine(J(f"{out}/points.json"))
        for w in (1, 2):
            launch(out, [job(p, w, None, f"{out}/ep/{p['id']}/probe{w}") for p in P if w == 1 or not (result(f"{out}/ep/{p['id']}/probe1") or {}).get("replay_ok")], tries=1)
        print(len(ready(out, True)), "points ready of", len(P)); return len(ready(out, True)) > 0
    J_, K = [], KA if stage == "A" else KB
    for p in ready(out, True):
        for i in (range(len(p["cands"])) if stage == "A" or p.get("diag") else finalists(out, p) or ()):
            J_ += [job(p, p["world"], p["cands"][i]["step"], f"{out}/ep/{p['id']}/{stage}_c{i}_{k}") for k in range(6 if stage == "A" and p.get("diag") else K)]
    launch(out, J_); print(stage, sum(os.path.exists(j["out"] + "/result.json") for j in J_), "of", len(J_), "finished"); return True


def fidelity(out):
    """restore twice in the same world and repeat all recorded calls, no planner"""
    ok_twice, ok_rec, n, m = 0, 0, 0, 0
    for e in J(f"{out}/fid.json"):
        n += 1; m += e["object_suite"]; a, b = [result(f"{out}/ep/fid/{e['id']}_{r}") for r in "ab"]
        if not a or not b: print(e["id"], "NO RESULT"); continue
        cm = max([dist_cm(x, y) for x, y in zip(a["trail"], b["trail"])], default=1e9) if len(a["trail"]) == len(b["trail"]) else 1e9
        st = steps_of(e["dir"]); r = J(e["dir"] + "/result.json"); same = a["codes"] == [list(code(s["result"])) for s in st if s.get("result") is not None]
        im = [hashlib.sha1(Path(f"{e['dir']}/img/{s['image']}").read_bytes()).hexdigest() for s in st]
        twice, rec = cm <= MAX_CM and a["codes"] == b["codes"] and a["success"] == b["success"], same and a["success"] == r["success"]
        ok_twice += twice; ok_rec += rec and e["object_suite"]
        print(f"{e['id']:10s} {'object' if e['object_suite'] else 'moving fixtures'}: twice {'same' if twice else 'DIFFERENT'} (max {cm:.4f} cm), against the recording: codes {'same' if same else 'differ'}, success {a['success']} / {r['success']}, identical images {sum(x == y for x, y in zip(a['images'], im))}/{len(im)}")
    good = n > 0 and m > 0 and ok_twice >= n - n // 12 and ok_rec >= m - m // 6      # one miss in 12, one in 6
    print("FIDELITY", "PASS" if good else "FAIL", f"twice {ok_twice}/{n}, object suite equal to the recording {ok_rec}/{m}"); return good


# ---------------------------------------------------------------- results
def decide(X):
    """X: (state, success rate of the best call - of the worst call) in stage B. Mean over states, states resampled"""
    g = collections.defaultdict(list); [g[s].append(d) for s, d in X]; v = [sum(x) / len(x) for x in g.values()]; r = random.Random(0)
    if len(v) < 2: return 0.0, -1.0, 1.0, False
    b = sorted(sum(r.choices(v, k=len(v))) / len(v) for _ in range(1000)); m = sum(v) / len(v)
    return m, b[25], b[974], m >= GO and b[25] > 0


def rows(out):
    for p in ready(out):
        f = finalists(out, p) or ()
        for i, c in enumerate(p["cands"]):
            (a, ra), (b, rb) = tries(out, p, i, "A"), tries(out, p, i, "B"); R = ra + rb; V = [r for r in R if r["valid"]]
            yield dict(point=p["id"], state=p["state"], task=p["task"], seed=p["seed"], step=p["step"], world=p["world"], call=c["step"]["call"], sampled=c["sampled"], recorded=c["recorded"],
                       successes=sum(a) + sum(b), tries=len(a) + len(b), A=[sum(a), len(a)], B=[sum(b), len(b)], role={0: "best", 1: "worst"}.get(f.index(i)) if i in f else None,
                       fidelity=dict(invalid=len(R) - len(V), max_cm=max([r["cm"] for r in V], default=None), same_image=sum(r["at"]["image"] == p["at"]["image"] for r in V), same_prompt=sum(r["at"]["text"] == p["at"]["text"] for r in V)),
                       tokens=c["step"].get("rec"), source=c["step"]["source"])


def table(out):
    R = list(rows(out)); g = collections.defaultdict(dict)
    with open(f"{out}/calls.jsonl", "w") as f: [f.write(json.dumps(r) + "\n") for r in R]
    for r in R:
        if r["role"] and r["B"][1]: g[r["point"]][r["role"]] = r
    X = [(v["best"]["state"], v["best"]["B"][0] / v["best"]["B"][1] - v["worst"]["B"][0] / v["worst"]["B"][1]) for v in g.values() if len(v) == 2]
    m, lo, hi, go = decide(X); bad = sum(r["fidelity"]["invalid"] for r in R); n = bad + sum(r["tries"] for r in R)
    used = len(open(f"{out}/started.txt").readlines()) if os.path.exists(f"{out}/started.txt") else 0
    if len(X) < 16 or n and bad / n > 0.2: go = False                      # too few points or too many unfaithful restores: no claim
    print(f"points {len(X)}, simulations started {used}, continuations {n}, invalid {bad}\nbest - worst call, new episodes: {100 * m:+.1f} points, 95% interval {100 * lo:+.1f}..{100 * hi:+.1f}\n{'GO' if go else 'STOP'}")


def token_row(r):
    if not r["tokens"]: return None
    d, i = r["tokens"]; x = json.loads(open(d + "/rec.jsonl").readlines()[i]); return dict(x, dir=d)


def export(out):
    g = collections.defaultdict(list); P, W = [], []; rng = random.Random(0)
    for r in rows(out):
        if r["role"] and r["B"][1]: r["successes"], r["tries"] = r["B"]       # chosen on stage A, so its rate there is too high or too low
        if r["tries"]: g[r["point"]].append(r)
    for k, R in g.items():
        q = sum(r["successes"] for r in R) / sum(r["tries"] for r in R)
        for r in R: r["q"] = (r["successes"] + 4 * q) / (r["tries"] + 4)       # few tries: pulled to the mean of the point
        S = [r for r in R if r["sampled"]]; n = sum(r["sampled"] for r in S)
        base = sum(r["sampled"] * r["q"] for r in S) / n if n else 0
        for r in S:                                                              # sampled at this very prompt by this policy: valid for a policy gradient
            if r["source"] == "sampled" and (x := token_row(r)): W.append(dict(x, point=k, state=r["state"], advantage=r["q"] - base, weight=r["sampled"] / n))
        b, w = max(R, key=lambda r: r["q"]), min(R, key=lambda r: r["q"]); d = lambda r: rng.betavariate(1 + r["successes"], 1 + r["tries"] - r["successes"])
        pr = sum(d(b) > d(w) for _ in range(4000)) / 4000; x, y = token_row(b), token_row(w)
        px = next((token_row(r) for r in S if r["source"] == "sampled"), None)
        if b is not w and pr >= 0.9 and x and y and px:
            P.append(dict(point=k, state=b["state"], prompt=px["prompt"], images=px["images"], dir=px["dir"], chosen=x["out"], rejected=y["out"], confidence=round(pr, 3)))
    for f, X in (("pairs", P), ("weights", W)):
        with open(f"{out}/{f}.jsonl", "w") as o: [o.write(json.dumps(x) + "\n") for x in X]
    print(len(P), "pairs,", len(W), "weighted decisions")


def power(sims=300):
    """points: base success ~ Beta(1.5, 1.5); each call adds N(0, sd); every try is a coin flip"""
    g = random.Random(0); clip = lambda x: min(1.0, max(0.0, x)); f = lambda p, k: sum(g.random() < p for _ in range(k)) / k
    for ka, kb in ((KA, KB), (2, 7)):
        for sd in (0.0, 0.1, 0.2, 0.3):
            go, eff = 0, []
            for _ in range(sims):
                X = []
                for i in range(KEEP):
                    b = g.betavariate(1.5, 1.5); q = [clip(b + g.gauss(0, sd)) for _ in range(CALLS)]; a = sorted((f(p, ka), g.random(), p) for p in q)
                    X.append((i, f(a[-1][2], kb) - f(a[0][2], kb)))
                m, _, _, y = decide(X); go += y; eff.append(m)
            print(f"tries A {ka} B {kb}  sd of call effect {sd:.1f}  best - worst {100 * sum(eff) / sims:+5.1f} points  P(go) {go / sims:.2f}", flush=True)


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "ep": simulate(J(a[0]))
    elif c == "run": sys.exit(0 if run(os.path.abspath(a[0]), a[1]) else 1)
    else: dict(head=lambda: head(os.path.abspath(a[0])), pick_head=lambda: pick_head(os.path.abspath(a[0]), os.path.abspath(a[1])), pick_fid=lambda: pick_fid(os.path.abspath(a[0]), os.path.abspath(a[1])), pick=lambda: pick(os.path.abspath(a[0]), os.path.abspath(a[1])), table=lambda: table(os.path.abspath(a[0])), export=lambda: export(os.path.abspath(a[0])), power=power)[c]()
