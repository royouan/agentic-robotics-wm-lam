"""Step 1: was there a better action? Replays recorded episodes to a failed grasp/place, forks the whole process there and
tries fixed alternatives, each ending in a standard place, judged by the task scorer + the 3 post-stop audits.
usage: altact.py RUNS_DIR/COND TASK OUT.jsonl [MAX_STATES_PER_EP] [EP_GLOB]     (env MICROG must match COND)
"""
import glob, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
T = Path(__file__).resolve().parents[1]
os.environ["HARNESS_BENCH"] = "guava"
sys.path[:0] = [str(T / "repo/harness")]
import paths; paths.use("single_arm")
import planner as P, guava_protocol as HG
import microg
from guava.inference import benchmark_engine as tm

SRC, TASK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MAXS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
PAT = sys.argv[5] if len(sys.argv) > 5 else "*"
GOAL = {"cube_stack_reverse": ("green cube", "red cube", "on"), "can_in_bin": ("can", "box", "in"),
        "tomato_near_potato": ("tomato", "potato", "near"), "apple_juice_order": ("apple", "juice", "left_of")}
FLAGS = P.gen_flags("default", "guava")

def audited(D):
    a = [microg.augment(tm.state(D.engine), D.engine, D.task)]; n = microg.audit_steps()
    for _ in range(3):
        D.engine.env._settle(n or 5); a.append(microg.augment(tm.state(D.engine), D.engine, D.task))
    return microg.success(a[0]), all(microg.success(x) for x in a)

def bad_steps(e):
    st, out = e["steps"], []
    for i, s in enumerate(st):
        c, r = s.get("call") or {}, s.get("result") or {}
        if c.get("name") not in ("grasp", "place") or "ok" not in r: continue
        silent = c["name"] == "place" and r["ok"] and not e["success"] and i + 1 < len(st) and (st[i + 1].get("call") or {}).get("name") == "done"
        if not r["ok"] or silent: out.append(i)
    return out[:MAXS]

def options(e, i):
    c = e["steps"][i]["call"]; g = GOAL[TASK]; a = c["arguments"]; o = a.get("object", g[0])
    pl = [s["call"]["arguments"] for s in e["steps"] if (s.get("call") or {}).get("name") == "place" and s["call"]["arguments"].get("object") == o]
    ref, rel = (pl[0].get("ref", g[1]), pl[0].get("relation", g[2])) if pl else (g[1], g[2])
    if c["name"] == "place": ref, rel = a.get("ref", ref), a.get("relation", rel)
    G, L, H = ("grasp", {"object": o}), ("locate", {"objects": [o, ref]}), ("home", {})
    PL = ("place", dict(a) if c["name"] == "place" else dict(pl[0]) if pl else {"object": o, "ref": ref, "relation": rel}); W = ("_wait", {"steps": 60})
    if c["name"] == "grasp":
        d = {"recorded": [(c["name"], a)], "look_first": [L, G], "home_first": [H, L, G], "wait_first": [W, L, G], "retry": [G, L, G]}
    else:
        d = {"recorded": [(c["name"], a)], "wait_first": [W, PL], "lift_first": [("lift", {"height_cm": 20}), PL],
             "carry_release": [("carry", dict(PL[1])), ("release", {})], "regrasp": [("release", {}), H, L, G, PL], "retry": [PL, L, G, PL]}
    return o, PL, d

def run_option(D, H, o, PL, seq):
    log, placed = [], False
    def do(n, a):
        if n == "_wait": D.engine.env._settle(a["steps"]); log.append([n, "OK"]); return
        r = H.call0(n, dict(a)); log.append([n, r.get("code")]); D.A.refresh()
    held = lambda: H.T.holding.get(H.arms[0]) == o
    for j, (n, a) in enumerate(seq):
        if n == "grasp" and held(): continue                       # "retry" stops once the object is held
        if n in ("place", "carry") and not held(): continue
        do(n, a)
        if n in ("place", "release"):
            placed = True
            if microg.success(microg.augment(tm.state(D.engine), D.engine, D.task)): break
    if held(): do(*PL)
    now, final = audited(D)
    return {"log": log, "success_now": now, "success": final}

def fork(D, H, o, PL, seq):
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        try: x = run_option(D, H, o, PL, seq)
        except BaseException as z: x = {"error": f"{type(z).__name__}: {z}"[:300], "tb": traceback.format_exc()[-600:]}
        with os.fdopen(w, "w") as f: f.write(json.dumps(x, default=str))
        os._exit(0)
    os.close(w)
    with os.fdopen(r) as f: s = f.read()
    os.waitpid(pid, 0); return json.loads(s) if s else {"error": "child died"}

eng = HG.make_engine(TASK, os.environ.get("SAM_URL", "http://127.0.0.1:8414"))
for f in sorted(glob.glob(f"{SRC}/{TASK}__{PAT}/episode.json")):
    e = json.load(open(f)); bad = bad_steps(e)
    if not bad: continue
    d = Path(os.environ.get("TMPDIR", "/tmp")) / "alt" / f"{os.path.basename(SRC)}_{Path(f).parent.name}"
    D = P.GuavaDriver(eng, TASK, e["seed"], e["episode"], d); D.system += P._system_addendum("guava", FLAGS)
    H = P._make_harness(D.A, P.guava_profile(), FLAGS); st = e["steps"]; same = {"ok": True, "at": None}; cnt = {"k": 0}
    call0 = H.call0 = H.call
    def call(n, a):
        k = cnt["k"]; cnt["k"] += 1
        if k in bad and same["ok"]:
            o, PL, opts = options(e, k)
            for name, seq in opts.items():
                t = time.time(); x = fork(D, H, o, PL, seq)
                x.update(cond=os.path.basename(SRC), task=TASK, seed=e["seed"], k=k, tool=n, recorded_code=st[k]["result"].get("code"), ep_success=e["success"], option=name, sec=round(time.time() - t, 1))
                open(OUT, "a").write(json.dumps(x) + "\n")
        r = call0(n, a); rec = st[k].get("result") or {}
        if json.dumps(r, default=P.jdefault, sort_keys=True) != json.dumps(rec, sort_keys=True) and same["ok"]:
            if r.get("code") != rec.get("code") or n in ("grasp", "place"): same.update(ok=False, at=k)
        return r
    H.call = call
    P.run_loop(D, H, None, "qwen", True, 0, replay=[(s["call"]["name"], s["call"]["arguments"]) for s in st[:bad[-1] + 1] if s.get("call")])
    print(Path(f).parent.name, "bad", bad, "replay identical", same, flush=True)
