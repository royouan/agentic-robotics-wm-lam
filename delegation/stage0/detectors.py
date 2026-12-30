"""One function per decision point. Each takes an Episode and yields (step, symptom, detail); step = the call AFTER which the decision is taken.
 trigger = every time the situation arises.   symptom = the log also shows that something went wrong there.
Only DP4 uses simulator success (success_after); the others use what the harness itself could see at run time or a few calls later."""
import json
from normalize import OKC

CFG = dict(regrasp_window=3, verify_window=2, release_window=3, loop_min=2, streak_min=3, num_tol=2.0)
CONTACT = ("OK", "EMPTY_GRASP", "SLIPPED", "NOT_CLOSED")                     # the fingers really closed: a post-grasp check is possible
RELEASED = ("OK", "OFF_TARGET", "RELEASED_NOT_SEEN", "MEASURE_UNSURE")       # the object really left the hand
FAIL_IGNORE = ("PASS", "UNKNOWN", "NOT_RUN", "GAVE_UP")
MANIP = ("grasp", "place", "release", "push", "press", "articulate", "twist", "carry", "handover", "pour", "lift", "move", "present")
LOOK = ("locate", "inspect", "verify", "home")
norm = lambda s: str(s or "").strip().lower()


def failed(p): return p["code"] not in OKC and p["code"] not in FAIL_IGNORE
def step_failed(s): return any(failed(p) for p in s["parts"] if p["tool"] not in ("locate", "inspect"))      # not finding an object at first is normal search, not a failed action


def dp1_post_grasp(ep, c=CFG):
    S = ep["steps"]
    for s in S:
        for p in s["parts"]:
            if p["tool"] != "grasp" or p["code"] not in CONTACT: continue
            why = [] if p["code"] == "OK" else [p["code"]]
            if p["code"] == "OK":                                             # said OK, but the same object is grasped again with no release in between
                for q in S[s["i"] + 1: s["i"] + 1 + c["regrasp_window"]]:
                    if any(x["tool"] in ("place", "release", "handover") and x["code"] in RELEASED for x in q["parts"]): break
                    if any(x["tool"] == "grasp" and norm(x["args"].get("object")) == norm(p["args"].get("object")) and x["arm"] == p["arm"] for x in q["parts"]): why.append("REGRASP"); break
            yield s["i"], bool(why), ",".join(why) or "OK"


def dp2_release(ep, c=CFG):
    S = ep["steps"]
    for s in S:
        for p in s["parts"]:
            if p["tool"] not in ("place", "release") or p["code"] not in RELEASED + ("RELEASE_FAIL",): continue
            why, obj = [] if p["code"] == "OK" else [p["code"]], norm(p["args"].get("object"))
            nxt = S[s["i"] + 1:]
            for q in nxt[:c["verify_window"]]:
                if any(x["tool"] == "verify" and x["code"] == "FAIL" for x in q["parts"]): why.append("VERIFY_FAIL"); break
            if obj and any(x["tool"] == "grasp" and norm(x["args"].get("object")) == obj for q in nxt[:c["release_window"]] for x in q["parts"]): why.append("REGRASP")
            yield s["i"], bool(why), ",".join(why) or "OK"


def _same(a, b, tol):
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)): return abs(a - b) <= tol
    return norm(a) == norm(b) if isinstance(a, str) and isinstance(b, str) else a == b


def dp3_recovery(ep, c=CFG):
    """first call of a run of failures = entering recovery. symptom = it did not get out: the same call again, or a long streak"""
    S, tol = ep["steps"], c["num_tol"] if ep["bench"] == "robotwin" else 1.0   # cm in RoboTwin; LIBERO distances are cm too, its xy are metres and never differ by 1
    i = 0
    while i < len(S):
        if not step_failed(S[i]): i += 1; continue
        j, streak, loop, last = i, 0, 1, None
        while j < len(S):
            s = S[j]
            if s["name"] in ("locate", "inspect", "verify") and not (s["name"] == "verify" and step_failed(s)): j += 1; continue       # looking again does not end the recovery
            if not step_failed(s): break
            streak += 1
            if last is not None and s["name"] == last["name"] and _same(s["call"], last["call"], tol): loop += 1
            last = s; j += 1
        why = (["LOOP%d" % loop] if loop >= c["loop_min"] else []) + (["STREAK%d" % streak] if streak >= c["streak_min"] else [])
        yield i, bool(why), ",".join(why) or S[i]["parts"][0]["code"]
        i = max(j, i + 1)


def dp4_termination(ep, c=CFG):
    """every done / give_up, and the first moment the task was solved but the model went on acting"""
    S, missed = ep["steps"], False
    for s in S:
        if s["name"] is None: continue                                          # time ran out while the model was answering: no call was made
        if s["name"] in ("done", "give_up"):
            why = [] if s["ok_after"] else ["GAVE_UP" if s["name"] == "give_up" else "FALSE_DONE"]
            if s["ok_after"] and s["name"] == "done" and any(p["code"] == "FAIL" for p in s["parts"]): why.append("TRUE_DONE_REJECTED")
            yield s["i"], bool(why), ",".join(why) or "TRUE_DONE"
        elif s["ok_after"] and not missed:
            rest = S[s["i"] + 1:]
            act = next((q for q in rest if q["name"] in MANIP or q["name"] == "bimanual"), None); fin = next((q for q in rest if q["name"] == "done"), None)
            if act and (fin is None or act["i"] < fin["i"]):
                missed = True; lost = any(not q["ok_after"] for q in rest if q["name"]); yield s["i"], lost or fin is None, "KEPT_ACTING" + ("_LOST" if lost else "") + ("_NEVER_DECLARED" if fin is None else "")      # never uses the final result


def dp5_arm_choice(ep, c=CFG):
    """RoboTwin only: another arm for the same object, or a handover"""
    if ep["bench"] != "robotwin": return
    last = {}
    for s in ep["steps"]:
        for p in s["parts"]:
            o = norm(p["args"].get("object"))
            if p["tool"] == "handover": yield s["i"], p["code"] not in OKC, "HANDOVER:" + p["code"]
            elif o and p["arm"] and p["tool"] in ("grasp", "press", "push", "articulate"):
                if last.get(o, p["arm"]) != p["arm"]: yield s["i"], failed(p), "ARM_SWITCH:" + p["code"]
                last[o] = p["arm"]


DPS = {"DP1_post_grasp": dp1_post_grasp, "DP2_release": dp2_release, "DP3_recovery": dp3_recovery, "DP4_termination": dp4_termination, "DP5_arm_choice": dp5_arm_choice}
