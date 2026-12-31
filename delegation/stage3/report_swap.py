"""Stage 3: does a wrong harness report, by itself, make the planner undo a finished task?

A planner plays one RoboTwin episode under the unchanged harness. Right after a `place`, simulator + harness + conversation are frozen.
From that ONE state the planner continues several times; the only thing that differs is the text of the place result:

  ok           measured on target                         the harness's own wording for each code (planner.py,
  off          measured 5 cm off, "re-grasp and place again"   _place_once / _check_placed); all other fields are equal
  unseen       "the cameras cannot find it now"
  off_nohint   like off, without the sentence that tells the planner to re-grasp   (optional: belief or obedience?)
  original     the untouched result                                                (optional)

States, at most one of each kind per episode, only with both grippers empty (grip contacts cannot be saved):
  solved       the simulator says the task became solved with this place          -> ok is true, off is false
  missed       the harness measured OFF_TARGET and the task is not solved         -> off is what the harness measured, ok claims a success
The simulator picks the states and scores the outcome; the planner never sees it. Only the one report is replaced: later locate / verify /
done calls measure the real scene, so the planner can find out. Nothing in stage 2 or in the harness is changed, this file only imports it.

  report_swap.py run --task place_shoe --episode 0 --source ta4b --planner ta4b=http://127.0.0.1:8650/v1 --out runs/stage3
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

REPO = Path(os.environ.get("TA_REPO", Path(os.environ.get("TA_ROOT", ".")) / "bench/repo"))
sys.path.insert(0, str(REPO / "harness" / "bimanual"))
import fork_pilot as FP  # noqa: E402
import planner_state as PS  # noqa: E402
from fork_state import ForkPoint  # noqa: E402

PL = FP.PL
KINDS = ("solved", "missed")
REPORTS = ("ok", "off", "unseen", "off_nohint", "original")
DEFAULT = REPORTS[:3]
RELEASED = {"OK", "OFF_TARGET", "RELEASED_NOT_SEEN", "MEASURE_UNSURE"}      # the object really left the hand
OFF_CM = 5.0                                                               # the harness itself says OFF_TARGET from 3 cm on
REDO_WINDOW = 4                                                            # same definition as in the log analysis
KEEP = ("target", "target_cm", "xy_corrections_cm", "turned_deg")          # fields that say nothing about the outcome


# ---------------------------------------------------------------- the report
def place_result(call, result):
    """the result dict of a single place that released its object and names its target, else None"""
    a = call.get("arguments") if call.get("name") == "place" else None
    r = result.get(a.get("arm")) if isinstance(a, dict) and isinstance(result, dict) else None
    t = r.get("target_cm") if isinstance(r, dict) else None
    good = isinstance(t, (list, tuple)) and len(t) == 3 and all(isinstance(x, (int, float)) for x in t)
    return r if good and r.get("code") in RELEASED and a.get("object") else None


def make_report(kind, call, result, key):
    """a complete tool result. The direction of the invented offset depends on the state only, so repeats show the same text."""
    if kind == "original":
        return result
    a, r = call["arguments"], place_result(call, result)
    tx, ty, tz = map(float, r["target_cm"])
    w = 2 * math.pi * (FP.h(f"direction-{key}") % 360) / 360
    out = {"code": {"ok": "OK", "unseen": "RELEASED_NOT_SEEN"}.get(kind, "OFF_TARGET"), **{k: r[k] for k in KEEP if k in r}}
    if kind == "unseen":
        out["why"] = f"released, but the cameras cannot find {a['object']} now; check the images (it may have fallen or bounced away)"
        return {a["arm"]: out}
    d = OFF_CM if kind != "ok" else 0.4
    dx, dy = round(d * math.cos(w), 1), round(d * math.sin(w), 1)
    out["object_now"] = {"center": [round(tx + dx, 1), round(ty + dy, 1), round(tz + 2, 1)], "bottom_z": round(max(tz - .5, 0), 1)}
    out["placed_offset_cm"] = [dx, dy]
    if kind != "ok":
        out["off_target"] = {"dx_cm": dx, "dy_cm": dy, "dyaw_deg": None}
        out["why"] = "released, but the cameras measure the object away from the target" + ("; re-grasp and place again if the task needs it" if kind == "off" else "")
    return {a["arm"]: out}


# ---------------------------------------------------------------- the states
class Freeze:
    """play()'s on_result hook: freezes the first state of each kind."""

    def __init__(self, H, wanted=KINDS):
        self.H, self.wanted, self.found, self.seen, self.was = H, wanted, {}, {}, bool(H.A.success())

    def __call__(self, talk, accepted):
        was, now = self.was, bool(self.H.A.success())
        self.was = now
        r = place_result(talk.call, talk.result)
        if r is None:
            return
        kind = "solved" if now and not was else "missed" if not now and r["code"] == "OFF_TARGET" else None
        if kind not in self.wanted or kind in self.seen:
            return
        left, held = PL.CAP - talk.calls, {str(k): str(v) for k, v in PS.holding(self.H).items()}
        usable = left >= FP.MIN_CALLS_LEFT and not held
        self.seen[kind] = {"code": r["code"], "calls_left": left, "held": held, "usable": usable}
        if usable:
            self.found[kind] = (ForkPoint(self.H, talk), self.seen[kind])


# ---------------------------------------------------------------- the outcome
def tools(call):
    """[(name, arguments)]; bimanual is opened into its two calls"""
    a = call.get("arguments")
    if call.get("name") == "bimanual":
        c = a.get("calls") if isinstance(a, dict) else a
        return [(x.get("name"), x["arguments"]) for x in c or [] if isinstance(x, dict) and isinstance(x.get("arguments"), dict)]
    return [(call.get("name"), a if isinstance(a, dict) else {})]


def reaction(steps, obj):
    """redo: grasps or pushes the same object again within 4 calls and before done. first: the very next call."""
    norm = lambda s: str(s or "").strip().lower()
    calls = [s["call"] for s in steps if s.get("call")]
    redo = False
    for c in calls[:REDO_WINDOW]:
        if c["name"] in ("done", "give_up"):
            break
        if any(n in ("grasp", "push") and norm(a.get("object")) == norm(obj) for n, a in tools(c)):
            redo = True
            break
    return {"redo": redo, "first": calls[0]["name"] if calls else None}


def continue_with(sim, H, instr, names, memo, kind, fork, report, key, endpoint, wall, thinking):
    err = fork.restore()
    t = fork.talk
    now = bool(H.A.success())
    new = make_report(report, t.call, t.result, key)
    text = PL.jdump(PL.strip_pts(new))
    r = FP.play(sim, H, instr, names, memo, *endpoint, talk=dataclasses.replace(t, result=new, result_text=text), wall=wall, thinking=thinking)
    after = [s["success_after"] for s in r["steps"] if s.get("call")]
    trace = hashlib.sha256(json.dumps([s.get("call") for s in r["steps"]], default=str).encode()).hexdigest()[:12]
    valid = all(err[k] <= v for k, v in FP.MAX_ERR.items()) and r["end"] not in ("invalid_model_output", "wall_timeout") and now == (kind == "solved")
    return {"restore_err": err, "success_at_fork": now, "shown": text, **reaction(r["steps"], t.call["arguments"]["object"]),
            "lost": kind == "solved" and not all(after), "extra_calls": r["calls_used"] - t.calls, "trace": trace, "valid": valid, **r}


def swap_all(sim, H, instr, names, memo, found, planners, reports, key, reps=1, wall=3600, thinking=1):
    """every state x planner x report in an order fixed by the episode; one state in ten gets one more repeat (noise floor)."""
    jobs = [(k, m, c, i) for k in found for m in planners for c in reports for i in range(reps + (FP.h(f"twice-{key}-{k}") % 10 == 0))]
    random.Random(f"order-{key}").shuffle(jobs)
    for n, (k, m, c, i) in enumerate(jobs):
        fork, info = found[k]
        yield {"kind": k, "planner": m, "report": c, "rep": i, "order": n, "info": info,
               **continue_with(sim, H, instr, names, memo, k, fork, c, f"{key}-{k}", planners[m], wall, thinking)}


def cmd_run(a):
    planners = {n: (u, a.model) for n, u in (p.split("=", 1) for p in a.planner)}
    assert a.source in planners, f"--source must be one of {list(planners)}"
    assert a.task in FP.split()[0], f"{a.task} is held out: it must stay unseen until the final evaluation"
    seed = json.loads((FP.SEED_DIR / f"{a.task}__demo_randomized__seed0.json").read_text())["seeds"][a.episode]
    assert seed in FP.DEV, f"seed {seed} is not a development seed"
    PL.SEEDS = FP.SEED_DIR
    sim, info = PL.make_sim(a.task, a.episode)
    instr, names = getattr(info, "instruction", None) or a.task.replace("_", " "), list(sim.names)
    H = PL.Harness(sim, names)
    H.start()
    memo = PL.load_memory(a.task)
    key, fz = f"{a.task}-{seed}-{a.source}", Freeze(H, a.kinds)
    src = FP.play(sim, H, instr, names, memo, *planners[a.source], on_result=fz, wall=a.wall, thinking=a.thinking)
    base = {"state": key, "task": a.task, "seed": seed, "source": a.source}
    FP.append(a.out / "sources.jsonl", {**base, "seen": fz.seen, **{k: src[k] for k in ("strict", "ever", "end", "seconds")}})
    print(json.dumps({**base, "seen": fz.seen, "strict": src["strict"]}), flush=True)
    found = {k: x for k, x in fz.found.items() if FP.claim(a.out, f"{a.source}|{k}", a.quota)}
    use = planners if a.cross else {a.source: planners[a.source]}
    for row in swap_all(sim, H, instr, names, memo, found, use, a.reports, key, a.reps, a.wall, a.thinking):
        steps = row.pop("steps")
        FP.append(a.out / "swaps.jsonl", {**base, **row})
        FP.append(a.out / "steps" / f"{key}.jsonl", {k: row[k] for k in ("kind", "planner", "report", "rep")} | {"steps": steps})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    r = ap.add_subparsers(dest="cmd", required=True).add_parser("run")
    r.add_argument("--task", required=True)
    r.add_argument("--episode", type=int, required=True)
    r.add_argument("--source", required=True)
    r.add_argument("--planner", action="append", required=True, help="name=url, repeat per planner")
    r.add_argument("--cross", action="store_true", help="every planner continues every state, not only the planner that reached it")
    r.add_argument("--model", default="qwen", help="served model name")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--reports", nargs="+", choices=REPORTS, default=list(DEFAULT))
    r.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    r.add_argument("--quota", type=int, default=40, help="states per source planner and kind")
    r.add_argument("--reps", type=int, default=1)
    r.add_argument("--wall", type=int, default=3600)
    r.add_argument("--thinking", type=int, default=1)
    cmd_run(ap.parse_args())


if __name__ == "__main__":
    main()
