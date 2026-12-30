"""Three decision points and, at each, two options:  a0 = the planner decides (H* unchanged),  a1 = the harness decides.

  point      fires when (only what the harness has seen by then)             a1
  DP2_place  a place released and the cameras measure it off target          re-grasp and repeat the same place once
  DP3_grasp  the first failed grasp of the episode                           unreachable -> the other arm; else arm home, look, grasp again
  DP4_done   a done was accepted although a check that measured FALSE was     refuse it once and name what was left out
             left out and never passed since, or the last action failed

No trigger reads the simulator. Dropping a check that could not be measured (ok = null) does NOT fire DP4: the H* tool text tells
the planner to do exactly that; such cases are only counted. After a1 the planner continues under plain H*.
"""
from __future__ import annotations

import copy
import json

POINTS = ("DP2_place", "DP3_grasp", "DP4_done")
ARMS = ("left", "right")
GRASP_FAIL = {"NOT_SEEN", "UNREACHABLE", "PLAN_FAIL", "EMPTY_GRASP", "SLIPPED", "NOT_CLOSED", "TARGET_MOVED", "POSE_ERR"}
ACTION_FAIL = GRASP_FAIL | {"PARTIAL", "SHORT", "OFF_TARGET", "RELEASED_NOT_SEEN", "RELEASE_FAIL", "HANDOVER_FAIL"}
LOOKS = {"locate", "inspect", "verify", "done", "home"}
UNREACHABLE = {"UNREACHABLE", "PLAN_FAIL"}


def _codes(result):
    if not isinstance(result, dict):
        return []
    if "code" in result:
        return [result["code"]]
    return [result[a]["code"] for a in ARMS if isinstance(result.get(a), dict) and "code" in result[a]]


class Watch:
    """follows one episode; update() returns [(point, features)] that fire at this tool result, each point at most once."""

    def __init__(self):
        self.false, self.null, self.last_action, self.fired, self.grasps, self.unmeasured_only = {}, {}, None, set(), 0, 0

    def update(self, call, result, accepted, calls_left):
        name, a = call.get("name"), call.get("arguments") or {}
        a = a if isinstance(a, dict) else {}                      # base4b sometimes sends a list; the harness answers ERROR, the episode goes on
        out = []
        if name in ("verify", "done") and isinstance(result, dict):
            now = {json.dumps(c.get("check")): c.get("ok") for c in result.get("checks") or []}
            if name == "done" and accepted:
                left = [k for k in self.false if now.get(k) is not True]
                bad = self.last_action in ACTION_FAIL
                if left or bad:
                    out.append(("DP4_done", {"reason": "dropped_failed_check" if left else "last_action_failed", "n_dropped": len(left),
                                             "last_action": self.last_action or "none", "dropped": left}))
                elif [k for k in self.null if now.get(k) is not True]:
                    self.unmeasured_only += 1
            for k, ok in now.items():
                self.false.pop(k, None)
                self.null.pop(k, None)
                if ok is not True:
                    (self.false if ok is False else self.null)[k] = 1
        elif name not in LOOKS:
            codes = _codes(result)
            self.last_action = next((c for c in codes if c in ACTION_FAIL), codes[0] if codes else "ERROR")
            r = result.get(a.get("arm")) if isinstance(result, dict) and a.get("arm") in ARMS else None
            r = r if isinstance(r, dict) else {}
            if name == "grasp":
                self.grasps += 1
                if r.get("code") in GRASP_FAIL and a.get("object"):
                    out.append(("DP3_grasp", {"code": r["code"], "earlier_grasps": self.grasps - 1, "named_part": bool(a.get("part"))}))
            turned = a.get("turn_deg") not in (None, "", 0) or a.get("face") or a.get("align")       # repeating it would turn the object twice
            if name == "place" and r.get("code") == "OFF_TARGET" and not turned:
                off = r.get("off_target") or {}
                known = off.get("dx_cm") is not None
                out.append(("DP2_place", {"offset_cm": round((off["dx_cm"] ** 2 + off["dy_cm"] ** 2) ** .5, 1) if known else -1.0,
                                          "fell_over": not known, "retried_inside": bool(r.get("regrasped"))}))
        out = [(p, {**f, "calls_left": calls_left}) for p, f in out if p not in self.fired]
        self.fired |= {p for p, _ in out}
        return out


# ---------------------------------------------------------------- a1: the harness decides
NOTE = "the harness did this by itself after your last call"


def _tag(result, arm, note):
    r = copy.deepcopy(result)
    if isinstance(r, dict) and isinstance(r.get(arm), dict):
        r[arm]["by_harness"] = note
    return r


def _place(H, call, result):
    a = copy.deepcopy(call["arguments"])
    g = H.call("grasp", {"arm": a["arm"], "object": a["object"]})
    if _codes(g) != ["OK"]:
        return _tag(g, a["arm"], NOTE + ": tried to pick the object up again and failed"), ["grasp"]
    return _tag(H.call("place", a), a["arm"], NOTE + ": picked the object up and repeated the placement"), ["grasp", "place"]


def _grasp(H, call, result):
    a = call["arguments"]
    arm, obj = a["arm"], a["object"]
    other = ARMS[arm == "left"]
    if result[arm]["code"] in UNREACHABLE and not H.holding.get(other):
        return _tag(H.call("grasp", {"arm": other, "object": obj}), other, f"{NOTE}: tried the {other} arm"), ["grasp_other_arm"]
    H.call("home", {"arm": arm})
    H.call("locate", {"objects": [obj]})
    return _tag(H.call("grasp", {"arm": arm, "object": obj}), arm, NOTE + ": moved the arm away, looked again and tried again"), ["home", "locate", "grasp"]


def refusal(features):
    what = ("these checks measured false earlier, never passed since, and were left out: " + "; ".join(features["dropped"])
            if features["dropped"] else f"the last action ended with {features['last_action']}")
    return f" -> done REJECTED: {what}. The task is probably not complete; correct it, or verify it again, before calling done."


def harness_decides(point, H, call, result, result_text, features, dump):
    """-> (text shown to the planner, tools the harness used). Any exception inside a tool is reported like H* reports it."""
    if point == "DP4_done":
        return result_text + refusal(features), []
    try:
        r, used = (_place if point == "DP2_place" else _grasp)(H, call, result)
    except Exception as e:  # noqa: BLE001
        H.A.T.plan_success = True
        r, used = {"code": "ERROR", "why": f"{type(e).__name__}: {e}"[:200]}, ["error"]
    return dump(r), used


def local_success(point, call, holding, name=None, arguments=None, result=None):
    """did the interrupted step itself get done? DP3: the object is held. DP2: the object was placed and measured on target."""
    obj = call["arguments"].get("object")
    if point == "DP3_grasp":
        return obj in holding.values()
    if point == "DP2_place":
        return name == "place" and (arguments or {}).get("object") == obj and _codes(result) == ["OK"]
    return False
