"""Fakes of branch/fakes.py with a task where grasp and place only work together: left + a and right + b succeed (90%), left + b and right + a fail (90%); after a top grasp the 4B offers one place only.
A grasp gives the same result every time, as measured on the server; FAKE_SLIP=1 makes it random; FAKE_FLAT=1 makes every combination a coin flip; FAKE_STOP=1: after a right grasp the 4B gives up (no next action)"""
import json, os, sys, time
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, D + "/../branch"]
import fakes, branch as B
L = fakes.LUCK


class Harness(fakes.Harness):
    def call(self, name, a):
        E = self.E
        if name == "grasp": E.grip = a["approach"]; E.held = not (os.environ.get("FAKE_SLIP") and L.random() < 0.5); return {"code": "OK" if E.held else "SLIPPED", "ok": E.held}
        if name == "place":
            p = 0.0 if not E.held else 0.5 if os.environ.get("FAKE_FLAT") or E.grip == "top" else 0.9 if (E.grip, a["ref"]) in (("left", "a"), ("right", "b")) else 0.1
            E.placed, E.held = E.held and L.random() < p, False; return {"code": "OK", "ok": True}
        return super().call(name, a)


SEEN = []
def chat(url, body, timeout):
    time.sleep(float(os.environ.get("FAKE_THINK", 0))); M = body["messages"]; SEEN.append(M); said = [m["content"] for m in M if m["role"] == "assistant"]; k = len(said); g = next((x for x in ("left", "right", "top") if k > 1 and x in said[1]), None)
    if k == 0: c = ("locate", {"objects": ["cup"]})
    elif k == 1: c = ("grasp", {"object": "cup", "approach": L.choice(["left", "right", "right"] + ["top"] * bool(os.environ.get("FAKE_TOP")))})
    elif not any('"place"' in x for x in said):
        if g == "right" and os.environ.get("FAKE_STOP"): c = ("give_up", {})
        elif k == 2: c = ("locate", {"objects": ["cup"]})                 # looks once before placing
        else: c = ("place", {"object": "cup", "ref": "a" if g == "top" else L.choice("ab")})
    else: c = ("done", {"checks": []})
    t = "thinking\n</think>\n\n<tool_call>\n" + json.dumps({"name": c[0], "arguments": c[1]}) + "\n</tool_call>"
    chat.last = {"prompt_token_ids": [1], "choices": [{"token_ids": [1], "finish_reason": "stop", "logprobs": {"content": [{"logprob": -0.5}]}}]}
    return t, None, {}, "stop"


def install():
    P = fakes.install(); fakes.Harness = Harness; P._make_harness = lambda A, prof, F: Harness(A); P.chat = chat; return P


if __name__ == "__main__":
    install(); import branch2; branch2.simulate(B.J(sys.argv[2]))
