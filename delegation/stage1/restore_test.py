"""One state: replay the log up to it, save, let the original go on, then restore and go on again (twice in this process, once in a fresh one).
restore_test.py run ID --url U --model M        restore_test.py fresh ID ..."""
import argparse, json, os, pickle, sys, time, traceback
import numpy as np
OUT = os.environ.get("OUT2", (os.environ.get("TA_ROOT", os.path.expanduser("~/y/microg")) + "/stage2/out"))
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("id"); ap.add_argument("--url"); ap.add_argument("--model", default="ta4b"); a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import state as S
from session import Session, P
pick = next(x for x in json.load(open((os.environ.get("TA_ROOT", os.path.expanduser("~/y/microg")) + "/stage2/picks.json"))) if x["id"] == a.id); D = f"{OUT}/{a.id}"; os.makedirs(D, exist_ok=True); T0 = time.time()


def write(name, x):
    json.dump(x, open(f"{D}/{name}.tmp", "w"), default=str); os.replace(f"{D}/{name}.tmp", f"{D}/{name}.json"); print(a.id, name, round(time.time() - T0), "s", flush=True)
def go(ses, name, snap=None):
    extra = {}
    if snap is not None: S.restore(ses, snap); extra["physics_error"] = S.physics_diff(S.save_physics(ses.sim.T.scene), snap["physics"])
    ses.log = []; r = ses.run(); np.savez_compressed(f"{D}/{name}.npz", **ses.first_obs); write(name, {**r, **extra, "n0": pick["n"]})


def controls(ses, snap):
    """how repeatable are the parts themselves, always from the same restored state?"""
    c, T = {}, ses.sim.T
    def part(name, f):
        try: c[name] = f()
        except Exception as e: c[name] = f"control failed: {type(e).__name__}: {e}"[:200]
    fresh = lambda: S.restore(ses, snap)
    def render():
        fresh(); r1 = ses.observe(); o1 = ses.last_obs; fresh(); r2 = ses.observe(); o2 = ses.last_obs; c["_req"] = r1
        d = [np.abs(o1[k].astype(int) - o2[k].astype(int)) for k in o1]
        return dict(same_text=r1[-1]["content"][-1] == r2[-1]["content"][-1], same_images=all(x.max() == 0 for x in d), mean=float(np.mean([x.mean() for x in d])), max=int(max(x.max() for x in d)))
    def llm(): t = [ses.ask(c["_req"])[0] for _ in range(3)]; return dict(n=3, different_replies=len(set(t)), different_calls=len({json.dumps(P.parse(x)[1:]) for x in t if x}))
    def settle():
        o = []
        for _ in range(2):
            fresh()
            for _ in range(250): T.scene.step()
            o.append(S.save_physics(T.scene))
        return dict(repeat=S.physics_diff(*o), drift_from_saved=S.physics_diff(o[0], snap["physics"]))
    def plan():
        o = []
        for _ in range(2): fresh(); o.append(T.robot.left_plan_path(ses.H.observe_pose("left").tolist()))
        if any(x.get("status") != "Success" for x in o): return dict(status=[x.get("status") for x in o])
        p = [np.asarray(x["position"]) for x in o]; return dict(same_length=len(p[0]) == len(p[1]), end_diff_rad=float(np.abs(p[0][-1] - p[1][-1]).max()), max_diff_rad=float(np.abs(p[0] - p[1]).max()) if p[0].shape == p[1].shape else None)
    def see():
        o = []
        for _ in range(2): fresh(); o.append(ses.H.perceive(ses.names))
        k = [n for n in o[0] if n in o[1]]; return dict(same_objects=set(o[0]) == set(o[1]), max_centre_cm=float(max([np.linalg.norm(np.asarray(o[0][n]["center"]) - np.asarray(o[1][n]["center"])) for n in k], default=0)))
    for n, f in (("render", render), ("llm", llm), ("physics_1s", settle), ("plan", plan), ("perception", see)): part(n, f)
    c.pop("_req", None); return c


ses = None
try:
    ses = Session(pick["task"], pick["episode"], a.url, a.model)
    if a.mode == "run":
        ses.forced(pick["texts"])
        same = [json.dumps(S_["result"]) == json.dumps(L) for S_, L in zip(ses.steps, pick["logged_results"])]
        base = dict(task=pick["task"], n=pick["n"], replay_same_results=sum(same), prefix_ended=ses.end)
        if ses.end: write("status", {**base, "status": "replay_ended_early"}); sys.exit()
        try: snap = S.save(ses)
        except S.Holding as h: write("status", {**base, "status": "skip_holding", "held": str(h)}); sys.exit()
        pickle.dump(snap, open(f"{D}/state.pkl", "wb")); write("status", {**base, "status": "saved", "kb": round(os.path.getsize(f"{D}/state.pkl") / 1024)})
        go(ses, "original"); go(ses, "restored1", snap); go(ses, "restored2", snap); write("controls", controls(ses, snap))
    else: go(ses, "fresh", pickle.load(open(f"{D}/state.pkl", "rb")))
except SystemExit: pass
except Exception as e: write(f"error_{a.mode}", dict(error=f"{type(e).__name__}: {e}"[:400], tb=traceback.format_exc()[-2500:]))
finally:
    if ses: ses.close()
    os._exit(0)
