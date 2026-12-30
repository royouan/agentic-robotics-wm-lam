"""Stage 2: does it help if the harness, not the planner, decides at a decision point?

One process = one RoboTwin episode. A source planner plays it under the unchanged H*; the first time each decision point fires
(interventions.py) the state is frozen. Then every planner continues from every frozen state under a0 (planner decides) and
a1 (harness decides once). Both options start from the RESTORED state: never compare a restored run with the original one.

  python harness/bimanual/fork_pilot.py split                                          # development / held-out tasks
  python harness/bimanual/fork_pilot.py seeds --task place_shoe --count 5              # expert-checked development seeds
  python harness/bimanual/fork_pilot.py run --task place_shoe --episode 0 --source base4b \
      --planner base4b=http://127.0.0.1:8001/v1 --planner ta4b=http://127.0.0.1:8000/v1 --out runs/stage2
  add --count-only to measure how often the points fire, without any fork

H* is not edited: this file only imports planner.py. tests/test_fork.py checks that play() sends the same requests as planner.main().
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import planner as PL  # noqa: E402
import interventions as IV  # noqa: E402
import planner_state as PS  # noqa: E402
from fork_state import ForkPoint  # noqa: E402

DEV = range(50000, 60000)                      # development seeds; the official 500 evaluation episodes start at 100000
SEED_DIR = Path(os.environ.get("FORK_SEEDS", str(PL._paths.OUT / "fork_dev_seeds")))
HELD_OUT = 15                                  # tasks never used in stage 2 or 3
SEEN = {"place_a2b_left", "stack_bowls_two", "hanging_mug", "stack_bowls_three", "handover_block"}     # used in the stage 1 restore check: development
MIN_CALLS_LEFT = 4                             # a continuation needs room to act
LOCAL_WINDOW = 5                               # calls after the fork in which the interrupted step counts as recovered
MAX_ERR = {"pos_m": 1e-3, "rot_rad": 0.01, "joint": 1e-3}


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def split():
    """fixed by the task names alone, so nobody can pick the held-out tasks after seeing results."""
    t = sorted((f.name.split("__")[0] for f in PL._paths.SEEDCACHE.glob("*__demo_randomized__seed0.json")), key=lambda x: (x in SEEN, h("stage2-" + x)))
    return sorted(t[HELD_OUT:]), sorted(t[:HELD_OUT])


@dataclasses.dataclass(frozen=True)
class Talk:
    """the conversation up to a tool result that the planner has not seen yet."""
    msgs: tuple = ()
    calls: int = 0
    rejects: int = 0
    call: dict | None = None
    result: object = None
    result_text: str | None = None


def ask(url, model, req, thinking, max_tokens):
    """one planner turn with planner.main()'s retry rule -> (text, think, name, args, error)."""
    err = None
    for att in range(4):
        try:
            body = {"model": model, "messages": req, "temperature": 0.0 if att == 0 else 0.6, "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
            text = json.load(PL.urllib_request(url, body))["choices"][0]["message"].get("content") or ""
            return (text, *PL.parse(text), None)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
            time.sleep((3 + 10 * att) * float(os.environ.get("FORK_RETRY_SCALE", 1)))
    return None, None, None, None, err


def play(sim, H, instr, names, memo, url, model, talk=Talk(), thinking=1, max_tokens=4096, wall=None, on_result=None):
    """planner.main()'s loop from any Talk. on_result(Talk, accepted) is called after every tool result, also after an accepted done."""
    msgs, k, rejects = list(talk.msgs), talk.calls, talk.rejects
    if not msgs:
        msgs = [{"role": "system", "content": PL.SYSTEM}]
    last, result_text, end, ever, steps, t0 = talk.call, talk.result_text, "action_limit", False, [], time.time()
    wall = wall or PL.WALL
    while k < PL.CAP and time.time() - t0 < wall:
        obs = sim.rd.observe()["images"]
        if k == 0:
            txt = (f"Task: {instr}\n" + (f"Task note (from earlier practice on this task):\n{memo['text']}\n" if memo else "")
                   + f"Objects in the scene: {', '.join(names)}\n")
        else:
            txt = f"Result of {last['name']}: {result_text}\n" + (f"Task goal (from the note): {memo['goal']}\n" if memo and memo["goal"] else "")
        txt += H.arm_text() + f"\nCalls used: {k}/{PL.CAP}."
        content = []
        for key, nm in (("head_camera", "head camera"), ("left_camera", "left wrist camera"), ("right_camera", "right wrist camera")):
            if key in obs:
                content += [{"type": "text", "text": nm + ":"}, {"type": "image_url", "image_url": {"url": PL.b64(obs[key])}}]
        msgs.append({"role": "user", "content": content + [{"type": "text", "text": txt}]})
        req, seen = [], 0
        for m in reversed(msgs):
            if isinstance(m["content"], list):
                seen += 1
                if seen > PL.KEEP_IMG_TURNS:
                    m = {"role": m["role"], "content": [c for c in m["content"] if c["type"] == "text"]}
            req.append(m)
        req.reverse()
        text, think, name, args, err = ask(url, model, req, thinking, max_tokens)
        if text is None:
            end = "invalid_model_output"
            steps.append({"k": k, "error": err})
            break
        msgs.append({"role": "assistant", "content": text})
        H.trace = []
        try:
            res = H.call(name, args)
        except Exception as e:  # noqa: BLE001
            res = {"code": "ERROR", "why": f"{type(e).__name__}: {e}"[:200]}
            H.A.T.plan_success = True
        res = PL.strip_pts(res)
        ok_now = H.A.success()
        ever = ever or ok_now or H.ever
        last = {"name": name, "arguments": args}
        steps.append({"k": k, "think": think, "call": last, "result": res, "success_after": ok_now, "holding": dict(H.holding)})
        k += 1
        result_text = PL.jdump(res)
        accepted = name == "done" and bool(res.get("all_pass"))
        if on_result is not None and name != "give_up" and (accepted or name != "done" or rejects < PL.MAX_REJECT):
            on_result(Talk(tuple(msgs), k, rejects, last, res, result_text), accepted)
        if name == "done":
            if accepted or rejects >= PL.MAX_REJECT:
                end = "model_done" if accepted else "done_after_rejections"
                break
            rejects += 1
            cks = res.get("checks") or []
            if cks and all(c.get("ok") is not False for c in cks):
                result_text += (" -> done REJECTED: some checks could not be measured (ok=null), nothing measured false; judge those from the "
                                "images and call done without them if the images show they hold.")
            else:
                result_text += " -> done REJECTED: the checks did not all pass; the task is not complete yet."
        if name == "give_up":
            end = "give_up"
            break
    if end == "action_limit" and time.time() - t0 >= wall:
        end = "wall_timeout"
    final = H.A.success()
    return {"end": end, "strict": bool(end in ("model_done", "done_after_rejections") and final), "final": final, "ever": bool(ever or final),
            "calls_used": k, "rejects": rejects, "seconds": round(time.time() - t0, 1), "steps": steps}


class Points:
    """freezes the first firing of each decision point; blind to how the episode ends."""

    def __init__(self, H, wanted=IV.POINTS, freeze=True):
        self.H, self.wanted, self.freeze, self.watch, self.found, self.fired = H, wanted, freeze, IV.Watch(), {}, {}

    def __call__(self, talk, accepted):
        left = PL.CAP - talk.calls
        for p, f in self.watch.update(talk.call, talk.result, accepted, left):
            held = {str(k): str(v) for k, v in PS.holding(self.H).items()}      # grip contacts cannot be saved: skipped, only counted
            ok = left >= MIN_CALLS_LEFT and not held
            self.fired[p] = {**f, "room": ok, "held": held}
            if self.freeze and p in self.wanted and ok:
                self.found[p] = (ForkPoint(self.H, talk), f)


def continue_from(sim, H, instr, names, memo, point, fork, feats, option, endpoint, wall, thinking):
    err = fork.restore()
    t = fork.talk
    row = {"restore_err": err, "success_at_fork": H.A.success(), "harness_used": []}
    if point == "DP4_done" and option == "a0":                                       # accepted: the episode is over, no planner turn needed
        s = bool(row["success_at_fork"])
        r = {"end": "model_done", "strict": s, "final": s, "ever": s, "calls_used": t.calls, "rejects": t.rejects, "seconds": 0.0, "steps": []}
    else:
        text = t.result_text
        if option == "a1":
            text, row["harness_used"] = IV.harness_decides(point, H, t.call, t.result, text, feats, lambda x: PL.jdump(PL.strip_pts(x)))
        row["shown"] = text
        done_now = point == "DP3_grasp" and IV.local_success(point, t.call, H.holding) or point == "DP2_place" and row["harness_used"][-1:] == ["place"] and '"code": "OK"' in text
        r = play(sim, H, instr, names, memo, *endpoint, talk=dataclasses.replace(t, result_text=text), wall=wall, thinking=thinking)
        row["local"] = bool(done_now or any(s.get("call") and IV.local_success(point, t.call, s["holding"], s["call"]["name"], s["call"]["arguments"], s["result"])
                                            for s in r["steps"][:LOCAL_WINDOW]))
    if point == "DP4_done":
        row["local"] = r["strict"]
    row["trace"] = hashlib.sha256(json.dumps([s.get("call") for s in r["steps"]], default=str).encode()).hexdigest()[:12]
    row["valid"] = all(err[k] <= v for k, v in MAX_ERR.items()) and r["end"] not in ("invalid_model_output", "wall_timeout")
    return {**row, **r}


def fork_all(sim, H, instr, names, memo, found, planners, key, wall=3600, thinking=1):
    """every point x planner x option, in an order fixed by the episode key; one state in ten is run twice."""
    jobs = [(p, m, o, rep) for p in found for m in planners for o in ("a0", "a1") for rep in range(1 + (h(f"twice-{key}-{p}") % 10 == 0))]
    random.Random(f"order-{key}").shuffle(jobs)
    for i, (p, m, o, rep) in enumerate(jobs):
        fork, feats = found[p]
        yield {"point": p, "planner": m, "option": o, "rep": rep, "order": i, "features": feats,
               **continue_from(sim, H, instr, names, memo, p, fork, feats, o, planners[m], wall, thinking)}


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, default=str) + "\n")


def claim(out, key, quota):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "quota.json", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        d = json.loads(f.read() or "{}")
        if d.get(key, 0) >= quota:
            return False
        d[key] = d.get(key, 0) + 1
        f.seek(0)
        f.truncate()
        f.write(json.dumps(d))
        return True


def cmd_split(a):
    dev, held = split()
    print(json.dumps({"development": dev, "held_out": held}, indent=1))


def cmd_seeds(a):
    """RoboDawn only accepts caches labelled with its own base (100000); the label stays, the seeds come from the dev range."""
    PL.M.VP.A = argparse.Namespace(guard=False, final_check=True, task_checker="v2", wall=720)
    sim = PL.M.SimEnv(a.task, seed_dir=str(SEED_DIR), task_config="demo_randomized", seed_base_index=0)
    c = sim.rd.seed_cache
    if not c["seeds"]:
        c["next_seed"] = DEV.start
    sim.rd.validate_seeds(a.count)
    assert all(s in DEV for s in c["seeds"]), "seed outside the development range"
    print(json.dumps({"task": a.task, "seeds": c["seeds"]}))


def cmd_run(a):
    planners = {n: (u, a.model) for n, u in (p.split("=", 1) for p in a.planner)}
    assert a.source in planners, f"--source must be one of {list(planners)}"
    assert a.task in split()[0], f"{a.task} is held out: it must stay unseen until the final evaluation"
    seed = json.loads((SEED_DIR / f"{a.task}__demo_randomized__seed0.json").read_text())["seeds"][a.episode]
    assert seed in DEV, f"seed {seed} is not a development seed"
    PL.SEEDS = SEED_DIR
    sim, info = PL.make_sim(a.task, a.episode)
    instr, names = getattr(info, "instruction", None) or a.task.replace("_", " "), list(sim.names)
    H = PL.Harness(sim, names)
    H.start()
    memo = PL.load_memory(a.task)
    key = f"{a.task}-{seed}-{a.source}"
    pts = Points(H, a.points, not a.count_only)
    src = play(sim, H, instr, names, memo, *planners[a.source], on_result=pts, wall=a.wall, thinking=a.thinking)
    base = {"state": key, "task": a.task, "seed": seed, "source": a.source}
    append(a.out / "sources.jsonl", {**base, "fired": pts.fired, "unmeasured_only": pts.watch.unmeasured_only, "strict": src["strict"], "ever": src["ever"],
                                     "end": src["end"], "seconds": src["seconds"]})
    print(json.dumps({**base, "fired": sorted(pts.fired), "strict": src["strict"], "seconds": src["seconds"]}), flush=True)
    found = {p: x for p, x in pts.found.items() if claim(a.out, f"{a.source}|{p}", a.quota)}
    for row in fork_all(sim, H, instr, names, memo, found, planners, key, a.wall, a.thinking):
        steps = row.pop("steps")
        append(a.out / "forks.jsonl", {**base, **row})
        append(a.out / "steps" / f"{key}.jsonl", {k: row[k] for k in ("point", "planner", "option", "rep")} | {"steps": steps})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("split")
    s = sp.add_parser("seeds")
    s.add_argument("--task", required=True)
    s.add_argument("--count", type=int, default=5)
    r = sp.add_parser("run")
    r.add_argument("--task", required=True)
    r.add_argument("--episode", type=int, required=True)
    r.add_argument("--source", required=True)
    r.add_argument("--planner", action="append", required=True, help="name=url, repeat per planner")
    r.add_argument("--model", default="qwen", help="served model name")
    r.add_argument("--out", type=Path, default=PL._paths.OUT / "stage2")
    r.add_argument("--points", nargs="+", choices=IV.POINTS, default=list(IV.POINTS))
    r.add_argument("--quota", type=int, default=50, help="states per source planner and decision point")
    r.add_argument("--wall", type=int, default=3600, help="safety limit; calls, not seconds, should end an episode")
    r.add_argument("--thinking", type=int, default=1)
    r.add_argument("--count-only", action="store_true")
    a = ap.parse_args()
    {"split": cmd_split, "seeds": cmd_seeds, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
