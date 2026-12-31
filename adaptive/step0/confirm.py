"""Step 0 pilot: does one more look before the episode ends help, and does the answer differ between planners?

One episode gives both harnesses. The planner plays under the unchanged harness until its `done` is accepted: there the default harness ends the
episode, so the simulator's verdict at that moment is the result of `base`. The same live episode then goes on once with one extra sentence:
`confirm` holds the first accepted done, names the checks that were left out, and asks for one more look. The next accepted done ends it.
Nothing is saved or restored, and both results share every call up to the first accepted done.
If no done is accepted, or fewer than MIN_LEFT calls remain, `confirm` never speaks and both results are the same.

  confirm.py --task place_shoe --episode 7 --planner ta4b=http://127.0.0.1:8670/v1 --out runs/step0
"""
import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("TA_REPO", Path(os.environ.get("TA_ROOT", ".")) / "bench/repo"))
sys.path.insert(0, str(REPO / "harness" / "bimanual"))
import fork_pilot as FP  # noqa: E402
import interventions as IV  # noqa: E402

MIN_LEFT = 3                    # one look, one correction or none, one more done
LOOK = IV.LOOKS | {"give_up"}   # everything else moves the robot


class FirstDone:
    """on_result for fork_pilot.play: remembers the first accepted done and the checks that the planner had left out."""

    def __init__(self, success):
        self.success, self.watch, self.talk, self.left, self.null, self.ok = success, IV.Watch(), None, [], [], None

    def __call__(self, talk, accepted):
        false, null = list(self.watch.false), list(self.watch.null)
        self.watch.update(talk.call, talk.result, accepted, FP.PL.CAP - talk.calls)
        if accepted and self.talk is None:
            now = {json.dumps(c.get("check")) for c in talk.result.get("checks") or [] if c.get("ok") is True}
            self.talk, self.left, self.null, self.ok = talk, [c for c in false if c not in now], [c for c in null if c not in now], bool(self.success())


def message(left, null):
    """neutral on purpose: it never says that the task has failed."""
    out = " -> done ON HOLD: take one more look before the episode ends. The checks you gave passed."
    if left:
        out += " Earlier checks that measured false and were left out now: " + "; ".join(left) + "."
    if null:
        out += " Earlier checks that could not be measured and were left out now: " + "; ".join(null) + "."
    return out + " Compare the current images with everything the task asks for. If all of it is done, call done again; if something is missing, correct it first."


def episode(sim, H, instr, names, memo, url, model, wall=3600, thinking=1):
    """-> (row, steps)"""
    fd = FirstDone(H.A.success)
    a = FP.play(sim, H, instr, names, memo, url, model, on_result=fd, wall=wall, thinking=thinking)
    row = {"base": a["strict"], "base_end": a["end"], "base_calls": a["calls_used"], "asked": False, "confirm": a["strict"], "confirm_end": a["end"],
           "confirm_calls": a["calls_used"], "left": fd.left, "null": fd.null, "moved": False, "ever": a["ever"], "seconds": a["seconds"]}
    steps = [{"part": "base", **s} for s in a["steps"]]
    if a["end"] == "model_done" and FP.PL.CAP - a["calls_used"] >= MIN_LEFT:
        assert fd.ok == a["strict"], "the scene changed between the accepted done and the end of the episode"
        t = dataclasses.replace(fd.talk, result_text=fd.talk.result_text + message(fd.left, fd.null))
        b = FP.play(sim, H, instr, names, memo, url, model, talk=t, wall=wall, thinking=thinking)
        moved = any((s.get("call") or {}).get("name") not in LOOK for s in b["steps"] if "call" in s)
        row.update(asked=True, confirm=b["strict"], confirm_end=b["end"], confirm_calls=b["calls_used"], confirm_final=b["final"], moved=moved, ever=a["ever"] or b["ever"],
                   seconds=round(a["seconds"] + b["seconds"], 1))
        steps += [{"part": "confirm", **s} for s in b["steps"]]
    return row, steps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--planner", required=True, help="name=url")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    PL = FP.PL
    assert a.task in FP.split()[0], f"{a.task} is held out: it must stay unseen until the final evaluation"
    seed = json.loads((FP.SEED_DIR / f"{a.task}__demo_randomized__seed0.json").read_text())["seeds"][a.episode]
    assert seed in FP.DEV, f"seed {seed} is not a development seed"
    PL.SEEDS = FP.SEED_DIR
    sim, info = PL.make_sim(a.task, a.episode)
    instr, names = getattr(info, "instruction", None) or a.task.replace("_", " "), list(sim.names)
    H = PL.Harness(sim, names)
    H.start()
    name, url = a.planner.split("=", 1)
    row, steps = episode(sim, H, instr, names, PL.load_memory(a.task), url, a.model)
    key = {"scene": f"{a.task}-{seed}", "task": a.task, "seed": seed, "planner": name, "rep": a.rep}
    FP.append(a.out / "episodes.jsonl", {**key, **row})
    FP.append(a.out / "steps" / f"{a.task}-{seed}-{name}-{a.rep}.jsonl", {**key, "steps": steps})
    print(json.dumps({**key, "end": row["base_end"], "asked": row["asked"], "seconds": row["seconds"]}), flush=True)      # no outcomes in the log


if __name__ == "__main__":
    main()
