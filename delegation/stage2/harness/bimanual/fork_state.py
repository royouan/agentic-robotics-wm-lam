"""Freeze and restore one decision point so that several continuations start from the same state.

A fork is only fair if nothing but the help message (or the harness's extra motion) differs between conditions. Three things
are frozen together:

  SimSnapshot      every dynamic body and articulation of the SAPIEN scene (pose, velocity, joint drive targets) and the plain
                   Python values of the RoboTwin task object (gripper commands, plan_success, stage_success_tag, ...)
  HarnessSnapshot  the harness object's own memory (holding, hold, perc, first, _touched, _rel_at, _lk_*, ...)
  ExtraSnapshot    lamps, perception globals, cuRobo's buffers and generators, Python, NumPy and torch generators

Restore happens in the process that made the snapshot: the renderer and the simulator objects cannot be moved between
processes. scene/pilot/snapshot.py (the older helper) keeps only actors that are direct attributes of the task, zeroes all
velocities and resets drive targets to the measured joint angles; see tests/test_fork.py for what that changes.
"""
from __future__ import annotations

import random
import sys
import types

import numpy as np

import planner_state as PS

PLAIN = (bool, int, float, complex, str, bytes, type(None), np.generic)


# ---------------------------------------------------------------- cloning plain Python state
def clone(v, by_ref, name=""):
    """deep copy of containers and arrays; anything else (simulator objects, models, functions) stays a shared reference and
    its name is appended to by_ref, so nothing is skipped silently."""
    if isinstance(v, PLAIN):
        return v
    if isinstance(v, np.ndarray):
        return v.copy() if v.dtype != object else np.array([clone(x, by_ref, name) for x in v.ravel()], dtype=object).reshape(v.shape)
    if type(v) is dict:
        return {k: clone(x, by_ref, f"{name}[{k!r}]") for k, x in v.items()}
    if type(v) in (list, tuple, set, frozenset):
        return type(v)(clone(x, by_ref, f"{name}[]") for x in v)
    by_ref.append(name)
    return v


def is_plain(v, depth=0):
    if isinstance(v, PLAIN):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype != object
    if depth > 6:
        return False
    if type(v) is dict:
        return all(isinstance(k, PLAIN) and is_plain(x, depth + 1) for k, x in v.items())
    if type(v) in (list, tuple, set, frozenset):
        return all(is_plain(x, depth + 1) for x in v)
    return False


# ---------------------------------------------------------------- simulator
def _dynamic(scene):
    import sapien
    out = []
    for e in scene.get_all_actors():
        c = e.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if c is not None:
            out.append((e, c))
    return out


def _f(x):
    return np.asarray(x, np.float32).copy()


def _scalar(x):
    return float(np.asarray(x).ravel()[0])


class SimSnapshot:
    SKIP = {"scene", "robot"}

    def __init__(self, T):
        import sapien
        self.T = T
        self.bodies = [(c, e.get_pose(), _f(c.linear_velocity), _f(c.angular_velocity), bool(c.kinematic)) for e, c in _dynamic(T.scene)]
        self.asleep = [bool(c.is_sleeping) for _, c in _dynamic(T.scene)]
        self.arts = []
        for a in T.scene.get_all_articulations():
            js = [(j, _scalar(j.get_drive_target()), _scalar(j.get_drive_velocity_target())) for j in a.get_active_joints()]
            self.arts.append((a, a.get_root_pose(), _f(a.get_root_linear_velocity()), _f(a.get_root_angular_velocity()),
                              _f(a.get_qpos()), _f(a.get_qvel()), _f(a.get_qf()), js))
        self.by_ref = []
        self.task = {k: clone(v, self.by_ref, k) for k, v in vars(T).items() if k not in self.SKIP and is_plain(v)}
        rb = getattr(T, "robot", None)
        self.robot = {k: clone(v, self.by_ref, k) for k, v in vars(rb).items() if is_plain(v)} if rb is not None else {}
        self._sapien = sapien

    def restore(self):
        for a, rp, rv, rw, q, qd, qf, js in self.arts:
            a.set_root_pose(rp)
            a.set_root_linear_velocity(rv)
            a.set_root_angular_velocity(rw)
            a.set_qpos(q)
            a.set_qvel(qd)
            a.set_qf(qf)
            for j, t, tv in js:
                j.set_drive_target(t)
                j.set_drive_velocity_target(tv)
        for (c, p, v, w, kin), asleep in zip(self.bodies, self.asleep):
            c.entity.set_pose(p)
            if not kin:
                c.set_linear_velocity(v)
                c.set_angular_velocity(w)
                c.put_to_sleep() if asleep else c.wake_up()
        ref = []
        for k in [k for k, v in vars(self.T).items() if k not in self.SKIP and k not in self.task and is_plain(v)]:
            delattr(self.T, k)                                       # a flag that did not exist at the fork
        for k, v in self.task.items():
            setattr(self.T, k, clone(v, ref, k))
        for k, v in self.robot.items():
            setattr(self.T.robot, k, clone(v, ref, k))

    def error(self):
        """largest deviation of the current scene from the snapshot: metres, radians (bodies) and joint units."""
        dp = dr = dq = 0.0
        for c, p, *_ in self.bodies:
            now = c.entity.get_pose()
            dp = max(dp, float(np.linalg.norm(np.asarray(now.p) - np.asarray(p.p))))
            dr = max(dr, float(2 * np.arccos(np.clip(abs(float(np.dot(now.q, p.q))), 0, 1))))
        for a, rp, rv, rw, q, *_ in self.arts:
            if len(q):
                dq = max(dq, float(np.max(np.abs(np.asarray(a.get_qpos()) - q))))
        return {"pos_m": dp, "rot_rad": dr, "joint": dq}


# ---------------------------------------------------------------- harness memory
class HarnessSnapshot:
    SKIP = {"sim", "A", "_sl_pm", "_dr_pm"}          # simulator handles; *_pm = kinematic models cached per arm (never change)

    def __init__(self, H):
        self.H, self.by_ref = H, []
        self.state = {k: clone(v, self.by_ref, k) for k, v in vars(H).items() if k not in self.SKIP and not isinstance(v, types.FunctionType)}

    def restore(self):
        d = vars(self.H)
        for k in [k for k, v in d.items() if k not in self.SKIP and k not in self.state and not isinstance(v, types.FunctionType)]:
            del d[k]                                                 # created after the fork (many are read with getattr defaults)
        for k, v in self.state.items():
            d[k] = clone(v, [], k)


class ExtraSnapshot:
    """what lives outside the task and harness objects: lamps, the perception module's globals, cuRobo's work buffers and all random
    generators including cuRobo's own. Buffers left over from an earlier branch change the next plan, so every restore first runs the
    same fixed plans (PS.flush_planner) and copies the same reference buffers back. Generators are restored last."""

    def __init__(self, H):
        self.T, self.pb = H.A.T, sys.modules.get("perception_base")
        T = self.T
        self.lamps = [(x, np.array(x.get_color())) for x in [*getattr(T, "point_light_lst", []), *getattr(T, "direction_light_lst", [])]]
        self.ambient = np.array(T.scene.ambient_light) if hasattr(getattr(T, "scene", None), "ambient_light") else None
        self.glob = (set(self.pb._BELOW), clone(self.pb._TABLE_X, [])) if self.pb else None
        self.rng = PS.save_rng(T)
        self.ses = types.SimpleNamespace(sim=types.SimpleNamespace(T=T), H=H, planner_ref=getattr(T, "_fork_planner_ref", None))
        self.has_planner = any(p is not None for p in PS._planners(T))
        if self.has_planner:
            PS.flush_planner(self.ses)
            if self.ses.planner_ref is None:                         # one reference per process (about 1.3 GB on the GPU)
                PS.keep_planner(self.ses)
                T._fork_planner_ref = self.ses.planner_ref
            PS.restore_rng(self.rng, T)                              # the source episode goes on with the numbers it would have had

    def restore(self):
        for x, c in self.lamps:
            x.set_color(c)
        if self.ambient is not None:
            self.T.scene.set_ambient_light(self.ambient)
        if self.glob:
            self.pb._BELOW.clear()
            self.pb._BELOW.update(self.glob[0])
            self.pb._TABLE_X = clone(self.glob[1], [])
        if self.has_planner:
            PS.flush_planner(self.ses)
            PS.reset_planner(self.ses)
        PS.restore_rng(self.rng, self.T)


class ForkPoint:
    """simulator + harness + RNG + the conversation at one decision point."""

    def __init__(self, H, talk):
        self.sim, self.harness, self.rng = SimSnapshot(H.A.T), HarnessSnapshot(H), ExtraSnapshot(H)
        self.env, self.env_state = H.sim, {k: clone(v, [], k) for k, v in vars(H.sim).items() if is_plain(v)}   # SimEnv counters
        self.talk = talk                                             # immutable record, see fork_pilot.Talk

    def restore(self):
        self.sim.restore()
        self.harness.restore()
        for k, v in self.env_state.items():
            setattr(self.env, k, clone(v, [], k))
        self.rng.restore()
        return self.sim.error()
