"""Fake simulator, tools and planner for the tests. run_loop, Branch and LiberoDriver stay the real ones.   fakes.py ep JOB.json = one simulation with the fakes
Fake task: grasp the cup (from the left it holds, from the right it usually slips), place it, done. Like LIBERO, reset() puts the fixture at an np.random position that is not in the saved state."""
import json, os, random, sys, types
import numpy as np
import branch as B

LUCK = random.Random(os.urandom(8))                                     # what a restored world does not fix: the planner's sampling
P_HOLD = {"left": 0.95, "right": 0.1, "top": 0.5}


class Env:
    suite_name, task_id, instruction, deadline = "fake", 0, "put the cup on the plate", None
    def __init__(self, task, seed): self.task, self.seed = task, seed; self.reset()
    def reset(self):
        self.cup = np.array([0.4, self.seed / 100, 0.0]); self.shelf = np.array([0.7, np.random.uniform(-0.05, 0.05), 0.1]); self.held = self.placed = False
        if os.environ.get("FAKE_DRIFT"): self.cup[0] += LUCK.uniform(0.02, 0.3)          # a simulator that does not come back to the same state
    def object_positions_base(self): return {"cup": self.cup, "shelf": self.shelf}
    def _native_tcp(self): return np.zeros(3), np.eye(3)
    def _opening(self): return 0.3 if self.held else 1.0
    def close_episode(self): pass


class Adapter:
    def __init__(self, env): self.E, self.inject, self.stats, self.names = env, None, {}, []
    def start_episode(self): self.E.reset()
    def annotated_rgb(self):
        im = np.zeros((32, 32, 3), np.uint8); im[int(self.E.cup[0] * 30), int(self.E.shelf[1] * 200) + 16] = 255; im[0, 0] = 255 * self.E.held; return im
    def success(self): return bool(self.E.placed)


class Harness:
    pending_image = None
    def __init__(self, A): self.E = A.E
    def state_text(self): return f"holding: {self.E.held}."
    def call(self, name, a):
        E = self.E
        if name == "locate": return {"objects": {"cup": {"center": [round(float(x), 3) for x in E.cup]}, "shelf": {"center": [round(float(x), 3) for x in E.shelf]}}}
        if name == "grasp": E.held = LUCK.random() < P_HOLD[a["approach"]]; return {"code": "OK" if E.held else "SLIPPED", "ok": E.held}
        if name == "place": E.placed, E.held = E.held, False; return {"code": "OK" if E.placed else "EMPTY_GRASP", "ok": E.placed}
        return {"all_pass": True, "checks": []}


SEEN = []
def chat(url, body, timeout):
    SEEN.append(body["messages"]); k = sum(m["role"] == "assistant" for m in body["messages"])
    c = [("locate", {"objects": ["cup"]}), ("grasp", {"object": "cup", "approach": LUCK.choice(["left", "right", "top"])}), ("place", {"object": "cup", "ref": "plate"}), ("done", {"checks": []})][min(k, 3)]
    t = "thinking\n</think>\n\n<tool_call>\n" + json.dumps({"name": c[0], "arguments": c[1]}) + "\n</tool_call>"
    chat.last = {"prompt_token_ids": [1, 2, k], "choices": [{"token_ids": list(t.encode()[:5]) + [len(t)], "finish_reason": "stop", "logprobs": {"content": [{"logprob": -0.5}] * 6}}]}
    return t, None, {}, "stop"


def install():
    P = B.load(); sys.modules["env_libero"] = types.SimpleNamespace(LiberoEnv=Env); sys.modules["adapter_libero"] = types.SimpleNamespace(LiberoAdapter=Adapter, CLOSED_W=0.004, OPEN_W=0.075, SAFE_Z=0.2)
    P._make_harness = lambda A, prof, F: Harness(A); P.chat = chat; return P


def episode(P, d, task, seed, world=None):
    """an ordinary recorded attempt, as main_libero writes it"""
    from pathlib import Path
    env = Env(task, seed); np.random.seed(world); D = P.LiberoDriver(env, Path(d)); D.system += P._system_addendum("libero", P.gen_flags("default", "libero")); S = P.run_loop(D, Harness(D.A), "", "qwen", 1, 4096)
    r = dict(success=D.A.success(), end_reason=S["end"], infra_error=None, calls=S["n_actions"], seconds=S["seconds"])
    B.write(d + "/result.json", r); B.write(d + "/episode.json", dict(r, steps=json.loads(json.dumps(S["steps"], default=P.jdefault)))); return D


if __name__ == "__main__":
    install(); B.simulate(B.J(sys.argv[2]))
