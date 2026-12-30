"""Restore test of the new ForkPoint (fork_state.py): replay the log up to the state, freeze, let the original go on, then restore and go on three times in the same process. usage: fork_test.py ID --url U"""
import argparse, json, os, sys, time, traceback
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("id"); ap.add_argument("--url"); ap.add_argument("--model", default="ta4b"); a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session import Session, P, REPO
sys.path.insert(0, REPO + "/bimanual")
import fork_state as FS, planner_state as PS
pick = next(x for x in json.load(open((os.environ.get("TA_ROOT", os.path.expanduser("~/y/microg")) + "/stage2/picks.json"))) if x["id"] == a.id); D = f"{os.environ['OUT2']}/{a.id}"; os.makedirs(D, exist_ok=True); T0 = time.time()
def write(n, x): json.dump(x, open(f"{D}/{n}.tmp", "w"), default=str); os.replace(f"{D}/{n}.tmp", f"{D}/{n}.json"); print(a.id, n, round(time.time() - T0), "s", flush=True)
ses = None
try:
    ses = Session(pick["task"], pick["episode"], a.url, a.model); ses.forced(pick["texts"]); h = PS.holding(ses.H)
    if ses.end or h: write("status", dict(status="skip", end=ses.end, held=str(h))); os._exit(0)
    f, talk = FS.ForkPoint(ses.H, None), ses.save_talk(); write("status", dict(status="saved", shared=sorted(set(f.harness.by_ref + f.sim.by_ref))))
    for name in ("original", "restored1", "restored2", "fresh"):      # "fresh" = third restore in this process (ForkPoint cannot move to another one)
        err = None
        if name != "original": err = f.restore(); ses.restore_talk(talk)
        ses.log = []; r = ses.run(); np.savez_compressed(f"{D}/{name}.npz", **ses.first_obs); write(name, {**r, "n0": pick["n"], "restore_error": err, "physics_error": err})
    f.restore(); ses.restore_talk(talk); q = ses.observe(); t = [ses.ask(q)[0] for _ in range(3)]
    write("llm", dict(n=3, different_replies=len(set(t)), different_calls=len({json.dumps(P.parse(x)[1:]) for x in t if x})))
except Exception as e: write("error", dict(error=f"{type(e).__name__}: {e}"[:400], tb=traceback.format_exc()[-2500:]))
finally: os._exit(0)
