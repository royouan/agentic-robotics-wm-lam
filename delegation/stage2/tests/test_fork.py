"""Checks of the stage 2 code that need neither RoboTwin assets nor a GPU:  python tests/test_fork.py  (from the repo root)

  loop       play() sends byte-identical requests to planner.main()
  triggers   what fires, what does not, and that no trigger can see simulator success
  fork       both options start from the same state; a0 repeats the source's next request exactly; a1 acts once
  analysis   on made-up data without any real difference between states, the oracle looks good and the cross-validated rule does not
  physics    real SAPIEN (CPU PhysX): restored trajectories against the original one, and against the older snapshot helper
Not covered here: RoboTwin scenes, rendering, SAM3 and the motion planner.
"""
import collections
import copy
import io
import json
import random
import sys
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "harness" / "bimanual"), str(ROOT / "eval")]

# stand-ins for the modules that import RoboTwin; planner.py itself is the real one
for name in ("scene_runner", "perception", "adapter_robotwin"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["scene_runner"].M = types.SimpleNamespace(VP=types.SimpleNamespace(), SimEnv=None)
sys.modules["adapter_robotwin"].RoboTwinAdapter = object
import analyze_fork as AN  # noqa: E402
import fork_pilot as FP  # noqa: E402
import fork_state as FS  # noqa: E402
import interventions as IV  # noqa: E402
PL = FP.PL
CUP = {"object": "cup"}
ON = ["on", "cup", "plate"]


# ---------------------------------------------------------------- a small world
# the left arm cannot reach the cup; the first placement misses by 8 cm, the second is right; the task is solved within 3 cm
class T_:
    def __init__(self):
        self.x, self.held, self.plan_success, self.scene, self.robot = 0.0, None, True, None, None


class Sim:
    def __init__(self):
        self.T, self.names, self.rd = T_(), {"cup": 1, "plate": 2}, self

    def observe(self):
        im = np.zeros((8, 8, 3), np.uint8)
        im[:, :] = int(abs(self.T.x) * 5) % 255
        return {"images": {"head_camera": im}}


class H_:
    def __init__(self, sim, names):
        self.sim, self.A = sim, types.SimpleNamespace(T=sim.T, success=lambda: abs(sim.T.x - 20) <= 3 and not sim.T.held)
        self.ever, self.trace, self.holding, self.memory = False, [], {}, {"tries": 0}

    def start(self):
        pass

    def arm_text(self):
        return f"Arms: {self.holding}"

    def call(self, name, a):
        t = self.sim.T
        if name == "grasp":
            if a["arm"] == "left":
                return {"left": {"code": "UNREACHABLE", "why": "try the other arm"}}
            t.held = self.holding["right"] = a["object"]
            return {"right": {"code": "OK"}}
        if name == "place":
            self.memory["tries"] += 1
            self.memory.setdefault("noise", []).append(float(np.random.rand()))
            t.held = None
            self.holding.pop(a["arm"], None)
            t.x = 12.0 if self.memory["tries"] == 1 else 20.0
            d = t.x - 20
            out = {"code": "OK" if abs(d) <= 3 else "OFF_TARGET", "placed_offset_cm": [d, 0.0]}
            if out["code"] != "OK":
                out.update(off_target={"dx_cm": d, "dy_cm": 0.0}, why="re-grasp and place again if the task needs it")
            return {a["arm"]: out}
        if name == "done":
            c = [{"check": q, "ok": abs(t.x - 20) <= 3} for q in a["checks"]]
            self.late_flag = True
            return {"all_pass": all(x["ok"] for x in c), "checks": c}
        return {a.get("arm", "right"): {"code": "OK"}}


def policy(kind, body):
    """careful: does what the result asks. stuck: repeats the failing grasp. careless: ignores a miss and drops the failing check."""
    last = body["messages"][-1]["content"][-1]["text"]
    g = lambda arm: ("grasp", {"arm": arm, **CUP})
    place, done = ("place", {"arm": "right", **CUP, "ref": "plate"}), lambda *c: ("done", {"checks": list(c)})
    if last.startswith("Task:"):
        return g("right" if kind == "careless" else "left")
    if "UNREACHABLE" in last:
        return g("left" if kind == "stuck" else "right")
    if last.startswith("Result of grasp"):
        return place
    if "left out" in last:
        return g("right")
    if "REJECTED" in last:
        return done() if kind == "careless" else g("right")
    return g("right") if "OFF_TARGET" in last and kind == "careful" else done(ON)


class Server:
    def __init__(self, kind):
        self.bodies, outer = [], self

        class Q(BaseHTTPRequestHandler):
            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(b)
                n, a = policy(kind, b)
                c = f"<think>ok</think>\n<tool_call>{json.dumps({'name': n, 'arguments': a})}</tool_call>"
                d = json.dumps({"choices": [{"message": {"content": c}, "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(d)))
                self.end_headers()
                self.wfile.write(d)

            def log_message(self, *a):
                pass
        self.s = HTTPServer(("127.0.0.1", 0), Q)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.s.server_port}/v1"


class NoSim:
    """SimSnapshot for the small world."""
    def __init__(self, T):
        self.T, self.by_ref, self.d = T, [], dict(vars(T))

    def restore(self):
        vars(self.T).clear()
        vars(self.T).update(self.d)

    def error(self):
        return {"pos_m": 0.0, "rot_rad": 0.0, "joint": 0.0}


ARGS = ("put the cup on the plate", ["cup", "plate"], {"text": "note", "goal": "cup on plate"})


class Loop(unittest.TestCase):
    def setUp(self):
        self.srv = {k: Server(k) for k in ("careful", "stuck", "careless")}
        self.real, FS.SimSnapshot = FS.SimSnapshot, NoSim

    def tearDown(self):
        FS.SimSnapshot = self.real

    def source(self, kind):
        sim = Sim()
        H = H_(sim, list(sim.names))
        pts = FP.Points(H)
        return sim, H, pts, FP.play(sim, H, *ARGS, self.srv[kind].url, "qwen", on_result=pts)

    def test_same_requests_as_planner_main(self):
        for kind in self.srv:
            ref, sim = Server(kind), Sim()
            old = PL.Harness, PL.make_sim, PL.load_memory, PL.P, sys.argv
            with tempfile.TemporaryDirectory() as d:
                PL.Harness, PL.P = H_, Path(d)
                PL.make_sim = lambda t, e: (sim, types.SimpleNamespace(instruction=ARGS[0], seed=1))
                PL.load_memory = lambda t: ARGS[2]
                sys.argv = ["planner.py", "--task", "toy", "--episode", "0", "--lane", "x", "--url", ref.url]
                try:
                    with redirect_stdout(io.StringIO()):
                        PL.main()
                finally:
                    PL.Harness, PL.make_sim, PL.load_memory, PL.P, sys.argv = old
            self.source(kind)
            self.assertGreaterEqual(len(ref.bodies), 4)
            self.assertEqual(ref.bodies, self.srv[kind].bodies)

    def fork(self, kind):
        sim, H, pts, src = self.source(kind)
        nxt = {p: self.srv[kind].bodies[f.talk.calls] for p, (f, _) in pts.found.items() if f.talk.calls < len(self.srv[kind].bodies)}
        n0 = {k: len(s.bodies) for k, s in self.srv.items()}
        rows = list(FP.fork_all(sim, H, *ARGS, pts.found, {k: (s.url, "qwen") for k, s in self.srv.items()}, "k"))
        new = [b for k, s in self.srv.items() for b in s.bodies[n0[k]:]]
        return pts, src, rows, nxt, new

    def test_failed_grasp(self):
        pts, src, rows, nxt, new = self.fork("stuck")
        self.assertEqual((list(pts.found), src["strict"]), (["DP3_grasp"], False))
        self.assertTrue(all(r["valid"] for r in rows))
        got = {(r["planner"], r["option"]): (r["local"], r["strict"]) for r in rows}
        # careless misses the plate either way; the harness only solves the grasp
        self.assertEqual(got, {("careful", "a0"): (True, True), ("careful", "a1"): (True, True), ("stuck", "a0"): (False, False),
                               ("stuck", "a1"): (True, True), ("careless", "a0"): (True, False), ("careless", "a1"): (True, False)})
        self.assertEqual({tuple(r["harness_used"]) for r in rows}, {(), ("grasp_other_arm",)})
        q, m = nxt["DP3_grasp"], len(nxt["DP3_grasp"]["messages"])
        first = [b for b in new if len(b["messages"]) == m]
        self.assertEqual(sum(b == q for b in first), sum(r["option"] == "a0" for r in rows))      # a0 = exactly what the source would have sent
        for b in first:
            self.assertEqual(b["messages"][:-1], q["messages"][:-1])
            self.assertIn(f"Calls used: 1/{PL.CAP}.", b["messages"][-1]["content"][-1]["text"])

    def test_missed_place_and_done(self):
        pts, src, rows, nxt, new = self.fork("careless")
        self.assertEqual((sorted(pts.found), src["strict"], src["end"]), (["DP2_place", "DP4_done"], False, "model_done"))
        got = {(r["point"], r["planner"], r["option"]): r["strict"] for r in rows}
        for k in self.srv:
            self.assertTrue(got["DP2_place", k, "a1"])
            self.assertEqual(got["DP2_place", k, "a0"], k != "careless")                          # stuck fixes it after the rejected done
            self.assertEqual((got["DP4_done", k, "a0"], got["DP4_done", k, "a1"]), (False, True))
        d = [r for r in rows if r["point"] == "DP4_done"]
        self.assertTrue(all(r["steps"] == [] for r in d if r["option"] == "a0"))                  # an accepted done costs no planner turn
        self.assertTrue(all('["on", "cup", "plate"]' in r["shown"] for r in d if r["option"] == "a1"))

    def test_held_object_is_skipped(self):
        sim = Sim()
        H = H_(sim, list(sim.names))
        pts, bad = FP.Points(H), {"left": {"code": "NOT_SEEN"}}
        H.holding["right"] = "cup"
        pts(FP.Talk(calls=2, call={"name": "grasp", "arguments": {"arm": "left", "object": "plate"}}, result=bad), False)
        self.assertEqual((pts.found, pts.fired["DP3_grasp"]["room"], pts.fired["DP3_grasp"]["held"]), ({}, False, {"right": "cup"}))

    def test_memory_and_rng_restored(self):
        sim, H, pts, _ = self.source("careless")
        p = pts.found["DP2_place"][0]
        p.restore()
        do = lambda: (H.call("place", {"arm": "right"}), copy.deepcopy(H.memory), np.random.rand(), random.random())
        a = do()
        H.brand_new, H.holding["left"] = 1, "x"
        p.restore()
        self.assertFalse(hasattr(H, "brand_new") or hasattr(H, "late_flag") or H.holding)
        self.assertEqual(repr(a), repr(do()))


class Triggers(unittest.TestCase):
    def fire(self, *steps):
        w, out = IV.Watch(), []
        for name, a, r, acc in steps:
            out += [p for p, _ in w.update({"name": name, "arguments": a}, r, acc, 20)]
        return out, w

    def test_done(self):
        C = lambda *x: {"all_pass": all(ok is True for _, ok in x), "checks": [{"check": c, "ok": ok} for c, ok in x]}
        up = ["upright", "cup"]
        done = lambda r: ("done", {}, r, r["all_pass"])
        self.assertEqual(self.fire(done(C((ON, False), (up, True))), done(C((up, True))))[0], ["DP4_done"])      # left out a failed check
        self.assertEqual(self.fire(done(C((ON, False))), done(C((ON, True))))[0], [])                            # it passed in the end
        out, w = self.fire(done(C((ON, None), (up, True))), done(C((up, True))))
        self.assertEqual((out, w.unmeasured_only), ([], 1))                                                      # H* tells the planner to do this
        part = ("articulate", {"arm": "left"}, {"left": {"code": "PARTIAL"}}, False)
        self.assertEqual(self.fire(part, done(C()))[0], ["DP4_done"])
        self.assertEqual(self.fire(part, ("press", {"arm": "left"}, {"left": {"code": "OK"}}, False), done(C()))[0], [])

    def test_place_and_grasp(self):
        off = {"left": {"code": "OFF_TARGET", "off_target": {"dx_cm": 3, "dy_cm": 4}}}
        P = lambda r, **k: ("place", {"arm": "left", **CUP, **k}, r, False)
        self.assertEqual(self.fire(P(off), P(off))[0], ["DP2_place"])                                            # once per episode
        self.assertEqual(self.fire(P(off, turn_deg=90))[0] + self.fire(P({"left": {"code": "OK"}}))[0], [])
        G = lambda c: ("grasp", {"arm": "left", **CUP}, {"left": {"code": c}}, False)
        self.assertEqual(self.fire(G("OK"), G("NOT_SEEN"), G("SLIPPED"))[0], ["DP3_grasp"])

    def test_malformed_arguments(self):
        bad = ("bimanual", [{"name": "grasp", "arguments": {"arm": "left", **CUP}}], {"code": "ERROR", "why": "list"}, False)
        good = ("grasp", {"arm": "left", **CUP}, {"left": {"code": "NOT_SEEN"}}, False)
        self.assertEqual(self.fire(bad, good)[0], ["DP3_grasp"])

    def test_split_is_fixed(self):
        dev, held = FP.split()
        self.assertEqual((len(dev), len(held), set(dev) & set(held)), (35, 15, set()))
        self.assertLessEqual(FP.SEEN, set(dev))
        self.assertEqual((dev, held), FP.split())


class Analysis(unittest.TestCase):
    def data(self, effect, n=100, seed=0):
        """effect(planner, code) = chance that the harness rescues minus chance that it breaks"""
        r, F, S = np.random.default_rng(seed), [], []
        for i in range(2 * n):
            src = ("base4b", "ta4b")[i % 2]
            f = {"code": ["NOT_SEEN", "UNREACHABLE"][r.integers(2)], "earlier_grasps": int(r.integers(6)), "calls_left": int(r.integers(5, 28))}
            fired = i < n
            S.append(dict(source=src, fired={"DP3_grasp": {**f, "room": True}} if fired else {}))
            for m in ("base4b", "ta4b") if fired else ():
                a0 = int(r.random() < .5)
                e = effect(m, f["code"])
                z = r.random()
                a1 = 1 - a0 if z < .15 else a0                                                     # symmetric churn: no net effect
                if e and r.random() < abs(e):
                    a1 = int(e > 0)
                for o, y in (("a0", a0), ("a1", a1)):
                    F.append(dict(point="DP3_grasp", planner=m, option=o, rep=0, valid=True, state=f"s{i}", task=f"t{i % 23}", source=src, features=f, strict=y, local=y, trace="x"))
        return F, S

    def run_(self, *a, **k):
        with redirect_stdout(io.StringIO()):
            return AN.report(*self.data(*a, **k), "base4b", "ta4b")

    def test_no_difference(self):
        c = collections.Counter()
        for seed in range(12):
            res, val = self.run_(lambda m, code: 0, seed=seed)
            c["H1"] += res["DP3_grasp", "local"][1] > 0 or res["DP3_grasp", "local"][2] < 0
            c["oracle"] += val["ta4b"]["oracle"] / 12
            c["rule"] += val["ta4b"]["rule"] / 12
        self.assertLessEqual(c["H1"], 2)
        self.assertGreater(c["oracle"], .02)                                                       # looks like headroom, is only churn
        self.assertLess(abs(c["rule"]), .015)

    def test_real_difference(self):
        res, val = self.run_(lambda m, code: .6 if m == "base4b" else (.5 if code == "UNREACHABLE" else -.5))
        self.assertGreater(res["DP3_grasp", "local"][1], 0)
        self.assertGreater(val["ta4b"]["rule"], val["ta4b"]["best fixed"] + .03)


# ---------------------------------------------------------------- real physics
def scene():
    import sapien
    import sapien.physx as px
    s = sapien.Scene([px.PhysxCpuSystem()])
    s.set_timestep(1 / 250)
    s.add_ground(0, render=False)
    b = s.create_articulation_builder()
    root = b.create_link_builder()
    lift = b.create_link_builder(root)
    up = sapien.Pose(q=[0.7071068, 0, -0.7071068, 0])
    lift.set_joint_properties("prismatic", [[-1, 1]], up, up)
    lift.add_box_collision(half_size=[.02, .08, .02], density=1000)
    mat = px.PhysxMaterial(1.0, 1.0, 0.0)
    for sg in (1, -1):
        f = b.create_link_builder(lift)
        q = [0.7071068, 0, 0, -0.7071068 * sg]
        f.set_joint_properties("prismatic", [[0, .06]], sapien.Pose([0, .07 * sg, -.06], q), sapien.Pose(q=q))
        f.add_box_collision(half_size=[.015, .008, .04], material=mat, density=1000)
    a = b.build(fix_root_link=True)
    a.set_root_pose(sapien.Pose([0, 0, .14]))
    J = a.get_active_joints()
    J[0].set_drive_property(4000, 400, 1000)
    for j in J[1:]:
        j.set_drive_property(1000, 60, 40)

    def box(p, h, name):
        x = s.create_actor_builder()
        x.add_box_collision(half_size=h, material=mat, density=300)
        e = x.build(name=name)
        e.set_pose(sapien.Pose(p))
        return e
    return s, a, J, box([0, 0, .03], [.02, .02, .03], "held"), box([.3, 0, .05], [.03, .03, .03], "sliding")


def older_helper(s, a, acts):
    import sapien
    import sapien.physx as px
    P, q = [(e, e.get_pose()) for e in acts], a.get_qpos().copy()

    def restore():
        for e, p in P:
            e.set_pose(sapien.Pose(p.p, p.q))
            c = e.find_component_by_type(px.PhysxRigidDynamicComponent)
            c.set_linear_velocity([0, 0, 0])
            c.set_angular_velocity([0, 0, 0])
        a.set_qpos(q)
        a.set_qvel(np.zeros_like(q))
        for j, v in zip(a.get_active_joints(), q):
            j.set_drive_target(float(v))
        for _ in range(20):
            s.step()
    return restore


class Physics(unittest.TestCase):
    def test_restore(self):
        try:
            import sapien
        except ImportError:
            self.skipTest("sapien not installed")
        s, a, J, held, sliding = scene()

        def go(n, close=None, z=None):
            for _ in range(n):
                if z is not None:
                    J[0].set_drive_target(z)
                if close is not None:
                    for j in J[1:]:
                        j.set_drive_target(.06 if close else 0.0)
                a.set_qf(a.compute_passive_force(True, True))
                s.step()
        go(250, True, 0.0)
        go(500, True, .10)
        self.assertGreater(held.get_pose().p[2], .12, "the gripper should hold the box in the air")
        T = types.SimpleNamespace(scene=s, robot=types.SimpleNamespace(left_gripper_val=0.0), stage_success_tag=False)
        c = sliding.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        for label, v in (("everything at rest", 0.0), ("one object still sliding", 0.6)):
            sliding.set_pose(sapien.Pose([.3, 0, .03]))
            go(250)
            c.set_linear_velocity([v, 0, 0])
            go(3)
            T.stage_success_tag = False
            vars(T).pop("new_flag", None)
            snap, old = FS.SimSnapshot(T), older_helper(s, a, [held, sliding])
            go(300)
            ref = np.r_[held.get_pose().p], np.r_[sliding.get_pose().p]
            dev = {}
            for name, fn in (("this module", snap.restore), ("older helper", old)):
                worst = np.zeros(2)
                for _ in range(3):
                    go(150, False, 0.0)                                 # wreck the scene: let the box fall
                    T.stage_success_tag = True
                    T.new_flag = True
                    fn()
                    if fn == snap.restore:
                        self.assertLess(snap.error()["pos_m"], 1e-6)
                        self.assertFalse(T.stage_success_tag or hasattr(T, "new_flag"))
                    go(300, True if fn == old else None)                # the older helper re-commands the gripper itself
                    worst = np.maximum(worst, [np.linalg.norm(held.get_pose().p - ref[0]), np.linalg.norm(sliding.get_pose().p - ref[1])])
                dev[name] = worst * 1000
                print(f"  sapien {sapien.__version__} | {label:25s} | {name:12s} | held {worst[0] * 1000:6.2f} mm | other {worst[1] * 1000:6.2f} mm")
            self.assertLess(dev["this module"].max(), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
