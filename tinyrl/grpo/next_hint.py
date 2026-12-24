"""One next call taken from a successful attempt at the same state, matched to how far the current attempt has got (training only).
Progress = acting calls the arm carried out, matched in order by tool and object (last word, no number). Grasping an object again or a rejected done moves the pointer back."""
import json, os, re
from pathlib import Path
SKIP = {"locate", "inspect", "verify", "home"}; TAG = "Suggested next call"
NO = {"EMPTY_GRASP", "PLAN_FAIL", "NOT_SEEN", "BUSY", "NOT_HELD", "BAD_ARG", "ERROR", "UNKNOWN_TOOL", "TARGET_MOVED", None}      # the arm did not do it
base = lambda v: (re.sub(r"\s*#\d+$", "", str(v or "")).strip().lower().split() or [""])[-1]                                 # 'black bowl #2' -> 'bowl'
def key(c): a = c.get("arguments") or {}; return c["name"], base(a.get("object"))
def did(x): return (x.get("result") or {}).get("code") not in NO       # places often work with RELEASED_NOT_SEEN or OFF_TARGET, so OK alone is too strict
def route(steps):                                              # the acting calls that led to the success, without tries that were redone, then the last done
    A = [x for x in steps if x.get("call") and x["call"]["name"] not in SKIP | {"done"} and did(x)]; out = []
    for x in A:
        if x["call"]["name"] == "grasp":                       # same object grasped again: the earlier try is dropped if it placed nothing properly
            g = [i for i, y in enumerate(out) if key(y["call"]) == key(x["call"])]
            if g and not any(y["call"]["name"] != "lift" and y["result"].get("code") == "OK" for y in out[g[-1] + 1:]): out = out[:g[-1]]
        out.append(x)
    d = [x["call"] for x in steps if x.get("call") and x["call"]["name"] == "done"]; return [x["call"] for x in out] + d[-1:]
def pointer(W, steps):
    p = 0; back = lambda p: max((i for i in range(p) if W[i]["name"] == "grasp"), default=0)
    for x in steps:
        c = x.get("call")
        if not c or c["name"] in SKIP: continue
        if c["name"] == "done": p = back(p)                    # still running, so this done was rejected
        elif c["name"] == "grasp" and key(c) in map(key, W[:p]): p = max(i for i in range(p) if key(W[i]) == key(c)) + 1      # grasped again: redo from there
        elif did(x): p = next((i + 1 for i in range(p, len(W)) if key(W[i]) == key(c)), p)
    return min(p, len(W) - 1)
def text(folder, steps):
    f = Path(os.environ["HINT_STEP_DIR"]) / f"{Path(folder).name}.json"
    if not f.exists(): return ""
    W = json.loads(f.read_text()); return f"{TAG} (from an earlier successful attempt; object numbers may differ, check the image): {json.dumps(W[pointer(W, steps)], ensure_ascii=False)}\n" if W else ""
