"""Fake LIBERO scene with true object positions, for labels.py. run_loop, replay, recording and queue are the real ones; goal geometry comes from progress.py. fakes3.py ep JOB = one simulation
Like the real tools these report what they believe: a grasp from the left says OK and holds nothing, from the right it takes the pudding; a place on "edge" says OK and the bowl rolls away afterwards"""
import json, os, random, sys, types
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, D + "/../branch", D + "/../progress"]
import branch as B, fakes, progress as G, test_progress as TP
L = random.Random(os.urandom(8)); GOAL = [["in", "bowl", "cab_top_region"], ["close", "cab_top_region"]]


class Env:
    suite_name, task_id, instruction, deadline = "libero_90", 0, "put the bowl in the drawer", None
    def __init__(self, task, seed): self.task, self.seed = task, seed; self.reset()
    def reset(self):
        self.p = TP.Problem(GOAL); self.p.pos["bowl"][1] += self.seed / 1000; self.env = types.SimpleNamespace(env=self.p); self.roll = 0.0; self.tcp = np.array([0.4, 0.0, 0.2]); self.g = 1.0
    def object_positions_base(self): return {k: np.array(v) for k, v in self.p.pos.items()}
    def _native_tcp(self): return self.tcp, np.eye(3)
    def _opening(self): return self.g
    def _set_gripper(self, v): self.g = v; return 1
    def _wait(self): self.p.pos["bowl"][0] += self.roll; return 10
    def close_episode(self): pass


class Adapter:
    tz = 0.0
    def __init__(self, env): self.E, self.inject, self.stats, self.names = env, None, {}, []; self.cache, self.first = {}, {}
    def start_episode(self): self.E.reset()
    def annotated_rgb(self): im = np.zeros((32, 32, 3), np.uint8); b = self.E.p.pos["bowl"]; im[int(b[0] * 30), int(b[1] * 30) + 10] = 255; im[0, :] = 255 * bool(self.E.p.held); return im
    def success(self): return bool(self.E.p.ok())
    def hand_pose(self): return np.r_[self.E.tcp, 1, 0, 0, 0]


class Harness:
    pending_image = None
    def __init__(self, A): self.A, self.E = A, A.E
    def _dir(self, w): return np.array(dict(left=[0, -1], right=[0, 1], front=[1, 0], back=[-1, 0])[w], float)
    def state_text(self): t = self.E.tcp; return f"Gripper: tcp [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}], opening 99%, holding: ?."
    def see(self, n):
        c = np.array(self.E.p.sim.data.get_site_xpos("cab_top_region") if n == "drawer" else self.E.p.pos[n], float); o = dict(min=c - 0.05, max=c + 0.05, center=c); self.A.cache[n] = o; self.A.first.setdefault(n, o); return o
    def call(self, name, a):
        E, p = self.E, self.E.p
        if name == "locate": return {"objects": {n: {"visible": True, "center": [round(float(x), 3) for x in self.see(n)["center"]]} for n in a["objects"]}}
        if name == "grasp":
            self.see(a["object"]); E._set_gripper(1.0); E._set_gripper(0.0); p.held = {"top": "bowl", "left": None, "right": "pudding"}[a["approach"]]; E.tcp = p.pos["bowl"] + [0, 0, 0.1]
            if os.environ.get("FAKE_DRIFT") and L.random() < 0.5: E.tcp = E.tcp + [0.02, 0, 0]
            return {"code": "OK", "ok": True, "object_motion_cm": {"bowl": 1.0}}
        if name == "lift":
            if p.held: p.pos[p.held][2] += 0.1
            return {"code": "OK"}
        if name == "place":
            if not p.held: return {"code": "NOT_HELD", "why": ""}
            x = p.pos[p.held]; x[:] = p.sim.data.get_site_xpos("cab_top_region") if a["ref"] == "drawer" else p.pos["plate"] + [0.04, 0, 0.04]; E._set_gripper(1.0)
            if p.held == "bowl" and a["ref"] == "plate": E.roll = 0.05
            p.held = None; return {"code": "OK", "ok": True}
        if name == "push": p.pos["bowl"][1] += (0.003 - p.q) * (G.gap(p, "in", "bowl", "cab_top_region") == 0); p.q = 0.003; return {"code": "OK", "ok": True}
        return {"all_pass": True, "checks": []}


def chat(url, body, timeout):
    k = sum(m["role"] == "assistant" for m in body["messages"]); go = [("locate", {"objects": ["bowl", "drawer", "plate"]}), ("grasp", {"object": "bowl", "approach": L.choice(["top", "top", "left", "right"])}), ("lift", {"height_cm": 10}), ("place", {"object": "bowl", "ref": L.choice(["drawer", "plate"]), "relation": "in"}), ("push", {"object": "drawer", "direction": "back"}), ("done", {"checks": []})][min(k, 5)]
    t = "thinking\n</think>\n\n<tool_call>\n" + json.dumps({"name": go[0], "arguments": go[1]}) + "\n</tool_call>"; chat.last = {"prompt_token_ids": [1, 2, k], "choices": [{"token_ids": [1], "finish_reason": "stop", "logprobs": {"content": [{"logprob": -0.5}]}}]}; return t, None, {}, "stop"


def install():
    P = B.load(); fakes.Env, fakes.Harness = Env, Harness; sys.modules["env_libero"] = types.SimpleNamespace(LiberoEnv=Env); sys.modules["adapter_libero"] = types.SimpleNamespace(LiberoAdapter=Adapter, CLOSED_W=0.004, OPEN_W=0.075, SAFE_Z=0.2); P._make_harness = lambda A, prof, F: Harness(A); P.chat = chat; return P


if __name__ == "__main__":
    install(); import labels; j = B.J(sys.argv[2]); (labels.simulate if "imgs" in j else B.simulate)(j)
