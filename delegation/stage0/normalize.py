"""Raw episode.json (RoboTwin or LIBERO harness) -> one common Episode dict. Read only; nothing here looks at a model or a simulator."""
import glob, json, os, re

DONE = ("model_done", "done_after_rejections")
OKC = ("OK", "EXECUTED")                       # result codes that mean "the tool did what was asked"
ARMS = ("left", "right")
# which logs belong to which model. RoboTwin: every folder of rt_runs is one model
LIBERO = {"ta4b": ["runs/b4/eval_base_dev1"], "qwen27b": ["runs/t27/eval_base_dev1"],
          "ta4b@hard_t1": ["runs/tc4/r0", "runs/tc4/r1"], "qwen27b@hard_t1": ["runs/tc27/r0", "runs/tc27/r1"]}   # hard states, sampled at temperature 1: never mixed with the greedy runs


def flat(call, res):
    """[(tool, arm, args, result)]: bimanual is opened into its two calls; one-arm results {'left': {...}} are unwrapped"""
    name, args, res = call.get("name"), call.get("arguments") or {}, res if isinstance(res, dict) else {}
    if not isinstance(args, dict): args = {"calls": args} if name == "bimanual" and isinstance(args, list) else {}      # malformed call: the harness answered ERROR, the episode still counts
    if name == "bimanual":
        out = []
        for c in args.get("calls") or []:
            if not isinstance(c, dict): continue
            a = c.get("arguments"); a = a if isinstance(a, dict) else {}; arm = a.get("arm")
            out.append((c.get("name"), arm, a, res.get(arm) if isinstance(res.get(arm), dict) else res))
        return out or [(name, None, args, res)]
    arm = args.get("arm") or args.get("to_arm")
    if name != "handover" and "code" not in res:
        sub = [res[a] for a in ARMS if isinstance(res.get(a), dict)]
        if sub: res = sub[0]
    return [(name, arm, args, res)]


def code_of(name, r):
    if name in ("verify", "done"): return {True: "PASS", False: "FAIL"}.get(r.get("all_pass"), "UNKNOWN")
    if r.get("code"): return str(r["code"])
    if name == "locate":
        o = r.get("objects") or {}; return "OK" if o and all(isinstance(v, dict) and v.get("visible") for v in o.values()) else "NOT_SEEN"
    return "ERROR" if r.get("error") else "UNKNOWN"


def episode(path, bench, model, task, eid):
    e = json.load(open(path)); steps, hold = [], {}
    for i, s in enumerate(e.get("steps") or []):
        parts = [dict(tool=n, arm=a, args=g, res=r, code=code_of(n, r)) for n, a, g, r in (flat(s["call"], s.get("result")) if s.get("call") else [])]
        for p in parts:                         # what the harness believes is held after this step
            n, arm, ok = p["tool"], p["arm"] or "one", p["code"] in OKC
            if n == "grasp" and ok: hold[arm] = p["args"].get("object")
            elif n == "handover" and ok: hold.clear(); hold[arm] = p["args"].get("object")
            elif n in ("place", "release") and p["code"] in ("OK", "OFF_TARGET", "RELEASED_NOT_SEEN", "MEASURE_UNSURE"): hold.pop(arm, None)
        steps.append(dict(i=i, name=(s.get("call") or {}).get("name"), call=s.get("call"), parts=parts, ok_after=bool(s.get("success_after")), hold=dict(hold), late=bool(s.get("late")), error=s.get("error")))
    if bench == "robotwin": end, strict, ever = e["finished_reason"], bool(e["success"]), bool(e["oracle_success"])
    else: end = e["end_reason"]; strict, ever = bool(e["success"]) and end in DONE, bool(e["success_ever"])
    return dict(bench=bench, model=model, task=task, seed=e.get("seed"), episode_id=eid, path=path, instruction=e.get("instruction"), end=end, strict=strict, ever=ever or strict,
                final_sim=bool(e.get("final_sim_success", e.get("success"))), infra=bool(e.get("infra_error")), steps=steps)


def files(root):
    for f in sorted(glob.glob(f"{root}/bench/rt_runs/*/*/shard_*/episode_*/episode.json")):
        p = f.split("/"); yield f, "robotwin", p[-5], p[-4], f"{p[-4]}/{p[-2]}"
    for m, dirs in LIBERO.items():
        for d in dirs:
            for f in sorted(glob.glob(f"{root}/{d}/*/episode.json")):
                t = f.split("/")[-2]; yield f, "libero90", m, t.split("_")[0], f"{os.path.basename(d)}/{t}"


def load(root):
    out, bad = [], []
    for a in files(root):
        try: out.append(episode(*a))
        except Exception as x: bad.append((a[0], f"{type(x).__name__}: {x}"))       # e.g. a file that is being written right now
    return out, bad
