"""Local (Mac, no GPU / SAM3 / VLM) test of the microgravity harness: real MuJoCo Guava scenes and real tool code, with
simulator segmentation in place of SAM3 and a scripted planner in place of the 4B model.
It tests the tools, not the model: perception here is cleaner than SAM3 and the planner never misjudges a result.

usage: sim_test.py TASK SEED [SEED...]   (env: MICROG, MICROG_TOOLS, MICROG_LATENCY, MICROG_GRASP)  -> one JSON line per episode
"""
import json, os, sys, time, tempfile
from pathlib import Path
import numpy as np
os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "cgl" if sys.platform == "darwin" else "egl"
if sys.platform == "darwin": os.environ.pop("PYOPENGL_PLATFORM")
T = Path(__file__).resolve().parents[1]; H = T / "repo/harness"; G = T / "guava"
os.environ["GUAVA_REPO"] = str(G); os.environ["HARNESS_BENCH"] = "guava"
sys.path[:0] = [str(H), str(G)]; os.chdir(G)
import paths; paths.use("single_arm")
import planner as U, guava_protocol as HG
import mujoco

BODY = {"green cube": "cubeB", "red cube": "cubeA", "can": "can_main", "box": "bin_root", "tomato": "tomato", "potato": "potato",
        "apple": "apple", "juice": "juice"}
PLAN = {"cube_stack_reverse": ("green cube", "red cube", "on", ["on", "green cube", "red cube"]),
        "can_in_bin": ("can", "box", "in", ["in", "can", "box"]),
        "tomato_near_potato": ("tomato", "potato", "near", ["next_to", "tomato", "potato"]),
        "apple_juice_order": ("apple", "juice", "left_of", ["left_of", "apple", "juice"])}


class SimMask:
    url = ""
    def __init__(self, engine): self.e = engine
    def get_mask(self, name, rgb):
        sim = self.e.env.rob.sim; m = sim.model._model
        cam = self.e.env._cam_cfg
        seg = sim.render(camera_name=cam.name, width=rgb.shape[1], height=rgb.shape[0], segmentation=True)[::-1]
        ok = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(BODY[name])}
        ids = [g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) in ok or int(m.geom_bodyid[g]) in ok]
        mask = (seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 1], ids)
        if mask.sum() < 10: raise RuntimeError("not visible")
        return mask


class Script:
    """locate -> grasp until OK -> place -> done; any failed result restarts at locate."""
    def __init__(self, task): self.o, self.r, self.rel, self.chk = PLAN[task]; self.next = "locate"; self.H = None
    def __call__(self, url, body, timeout=0):
        held = self.H is not None and self.H.T.holding.get(self.H.arms[0]) == self.o
        last = self.last() if self.H is not None else None
        n = self.next
        if n == "check_grasp": n = "place" if held else "locate"
        if n == "check_place": n = "done" if last and last.get("ok") is not False and last.get("code") == "OK" else ("place" if held else "locate")
        if n == "check_done": n = "locate"
        a = {"locate": {"objects": [self.o, self.r]}, "grasp": {"object": self.o},
             "place": {"object": self.o, "ref": self.r, "relation": self.rel}, "done": {"checks": [self.chk]}}[n]
        self.next = {"locate": "grasp", "grasp": "check_grasp", "place": "check_place", "done": "check_done"}[n]
        t = "<think>\n\n</think>\n\n<tool_call>\n" + json.dumps({"name": n, "arguments": a}) + "\n</tool_call>"
        return t, None, {}, "stop"
    def last(self): return self.res


class MjIK:
    """Damped least squares IK on a scratch MjData (pybullet does not build on this Mac); same interface as IKPoseSolver."""
    def __init__(self, robot_cfg, env): self.env = env; self.d = None
    def solve(self, target_pos, target_quat, q0):
        rob = self.env.rob; m = rob.sim.model._model
        if self.d is None or self.m is not m: self.m, self.d = m, mujoco.MjData(m)
        d = self.d; d.qpos[:] = rob.sim.data._data.qpos
        r = rob.robots[0]; qi = list(r._ref_joint_pos_indexes); vi = list(r._ref_joint_vel_indexes)
        lo, hi = m.jnt_range[[m.dof_jntid[v] for v in vi]].T
        q = np.array(q0, float); mid = np.array([0, 0, 0, -2.0, 0, 2.2, 0.785])
        b, e = self.env._base_idx, self.env._eef_idx; jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(300):
            d.qpos[qi] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            R = d.xmat[b].reshape(3, 3); ep = d.xpos[b] + R @ np.asarray(target_pos) - d.xpos[e]
            qb = d.xquat[b]; tw = np.zeros(4); mujoco.mju_mulQuat(tw, qb, np.asarray(target_quat, float))
            inv = np.zeros(4); dq = np.zeros(4); er = np.zeros(3)
            mujoco.mju_negQuat(inv, d.xquat[e]); mujoco.mju_mulQuat(dq, tw, inv)
            if dq[0] < 0: dq = -dq
            mujoco.mju_quat2Vel(er, dq, 1.0)
            err = np.r_[ep, er]
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3: break
            mujoco.mj_jacBody(m, d, jp, jr, e); J = np.vstack([jp, jr])[:, vi]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            q = np.clip(q + np.clip(Ji @ err + 0.05 * (np.eye(7) - Ji @ J) @ (mid - q), -0.2, 0.2), lo + 0.01, hi - 0.01)
        return q


def main():
    import guava.robot.ik as ik; ik.get_ik_solver = MjIK
    import guava.inference.rollout_env as RE
    if hasattr(RE, "get_ik_solver"): RE.get_ik_solver = MjIK
    import guava.perception as GP; GP.get_position_solver = lambda *a, **k: SimMask(None)
    task, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
    eng = HG.make_engine(task, "http://127.0.0.1:1")
    sm = SimMask(eng); eng.perception = sm; eng.ctx.perception = sm
    out = Path(os.environ.get("OUT") or tempfile.mkdtemp())
    flags = U._flagset("default", "guava") if hasattr(U, "_flagset") else set(U.DEFAULT_FLAGS["guava"]) if hasattr(U, "DEFAULT_FLAGS") else {"post_release", "honest_done", "fail_post"}
    for s in seeds:
        t0 = time.time(); D = U.GuavaDriver(eng, task, s, s, out / f"{task}_{s}")
        D.system += U._system_addendum("guava", flags)
        Hn = U._make_harness(D.A, U.guava_profile(), flags); pl = Script(task); pl.H = Hn; pl.res = None
        c0 = Hn.call
        def call(name, args, c0=c0, pl=pl):
            pl.res = c0(name, args); return pl.res
        Hn.call = call; U.chat = pl
        d = eng.env.rob.sim.data; ts = float(d.time)
        S = U.run_loop(D, Hn, "", "script", 1, 64)
        r = D.finish(S, "script", t0)
        codes = [f"{x['call']['name']}:{(x.get('result') or {}).get('code') or (x.get('result') or {}).get('all_pass', '')}" for x in S["steps"] if x.get("call")]
        print(json.dumps({"task": task, "seed": s, "microg": os.environ.get("MICROG", "0"), "success": bool(r["success"]), "end": r["end_reason"],
                          "dec": r["decisions"], "sim_s": round(float(eng.env.rob.sim.data.time) - ts, 1), "wall": r["seconds"],
                          "gap": r["audit_gap_cm"], "checks": (r["scorer_final"] or {}).get("checks"), "codes": codes}, default=str), flush=True)

main()
