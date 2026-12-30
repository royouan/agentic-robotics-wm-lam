"""Save / restore of one RoboTwin episode in the middle: physics, simulator bookkeeping, harness memory, conversation, budget, random generators.
Everything saved is plain data (picklable) and keyed by scene order + name, so a state can go back into the same process or into a fresh scene of the same seed.
NOT saved (known limits): contacts / friction warm start of the physics engine. States with an object in a gripper are therefore refused (Holding)."""
import copy, os, random, sys, types
import numpy as np
PLANNER_REF = os.environ.get("PLANNER_REF") == "1"
PHYS_FLUSH = os.environ.get("PHYS_FLUSH", "0") == "1"

LIMITS = ["object in a gripper: refused, grip contacts cannot be serialised", "contact and friction warm start of resting objects is not saved (small drift possible)",
          "ray-tracing noise, SAM3 and the language model server keep no state that could be saved"]
SIMPLE = (bool, int, float, str, type(None), np.ndarray, np.generic)
class Holding(Exception): pass
class Mismatch(Exception): pass


# ------------------------------------------------------------------ physics
def _dyn(scene):
    import sapien
    out = []
    for e in scene.get_entities():
        c = e.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if c is not None and not isinstance(c, sapien.physx.PhysxArticulationLinkComponent): out.append((e, c))
    return out
_a = lambda x: np.array(x, copy=True)
def _pose(p): return _a(p.p), _a(p.q)


def save_physics(scene):
    dyn = [dict(name=e.get_name(), pose=_pose(e.get_pose()), v=_a(c.get_linear_velocity()), w=_a(c.get_angular_velocity()), sleeping=bool(c.is_sleeping), kinematic=bool(c.get_kinematic())) for e, c in _dyn(scene)]
    arts = [dict(name=a.get_name(), root=_pose(a.get_root_pose()), rv=_a(a.get_root_linear_velocity()), rw=_a(a.get_root_angular_velocity()), q=_a(a.get_qpos()), qd=_a(a.get_qvel()), qf=_a(a.get_qf()),
                 target=[_a(j.get_drive_target()) for j in a.get_active_joints()], vtarget=[_a(j.get_drive_velocity_target()) for j in a.get_active_joints()]) for a in scene.get_all_articulations()]
    return dict(dyn=dyn, arts=arts)


def restore_physics(scene, S):
    import sapien
    D, A = _dyn(scene), scene.get_all_articulations()
    if [e.get_name() for e, _ in D] != [d["name"] for d in S["dyn"]] or [a.get_name() for a in A] != [a["name"] for a in S["arts"]]: raise Mismatch("the scene does not contain the saved objects in the saved order")
    for a, s in zip(A, S["arts"]):
        a.set_root_pose(sapien.Pose(*s["root"])); a.set_qpos(s["q"]); a.set_qvel(s["qd"]); a.set_qf(s["qf"])
        try: a.set_root_linear_velocity(s["rv"]); a.set_root_angular_velocity(s["rw"])
        except Exception: pass                  # fixed base: always zero
        for j, t, v in zip(a.get_active_joints(), s["target"], s["vtarget"]): j.set_drive_target(t); j.set_drive_velocity_target(v)
    for (e, c), s in zip(D, S["dyn"]):
        e.set_pose(sapien.Pose(*s["pose"]))
        if s["kinematic"]: continue
        c.set_linear_velocity(s["v"]); c.set_angular_velocity(s["w"])
        if s["sleeping"]: c.put_to_sleep()
        else: c.wake_up()


def flush_physics(scene, S):
    """drops the contacts (and their warm start) left over from whatever ran before: objects far apart for one step, then everything back. Without it the first step after a restore depends on the previous branch."""
    import sapien
    for k, ((e, c), s) in enumerate(zip(_dyn(scene), S["dyn"])):
        if not s["kinematic"]: e.set_pose(sapien.Pose([50 + 5 * k, 50, 50], s["pose"][1])); c.set_linear_velocity([0, 0, 0]); c.set_angular_velocity([0, 0, 0]); c.wake_up()
    scene.step(); restore_physics(scene, S)


def physics_diff(A, B):
    """largest differences: object position (cm), object rotation (deg), joints (rad or m), joint targets"""
    ang = lambda p, q: float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(p, q)) / np.linalg.norm(p) / np.linalg.norm(q), 0, 1))))
    m = lambda v: float(max(v, default=0.0))
    return dict(pos_cm=m(100 * np.linalg.norm(a["pose"][0] - b["pose"][0]) for a, b in zip(A["dyn"], B["dyn"])), rot_deg=m(ang(a["pose"][1], b["pose"][1]) for a, b in zip(A["dyn"], B["dyn"])),
                joint=m(np.abs(a["q"] - b["q"]).max() for a, b in zip(A["arts"], B["arts"]) if len(a["q"])), target=m(np.abs(np.ravel(x) - np.ravel(y)).max() for a, b in zip(A["arts"], B["arts"]) for x, y in zip(a["target"], b["target"])))


# ------------------------------------------------------------------ random generators, including cuRobo's own ones
def _walk(roots, want):
    """all objects of the class named `want` reachable from cuRobo objects, in a fixed order"""
    seen, out, todo = set(), [], list(roots)
    while todo:
        o = todo.pop(0)
        if id(o) in seen: continue
        seen.add(id(o))
        if isinstance(o, dict): todo += list(o.values()); continue
        if isinstance(o, (list, tuple)): todo += list(o); continue
        if isinstance(o, types.MethodType): todo.append(o.__self__); continue
        if not (type(o).__module__ or "").startswith("curobo"): continue
        if want in [c.__name__ for c in type(o).__mro__]: out.append(o)
        todo += [v for v in getattr(o, "__dict__", {}).values() if not isinstance(v, SIMPLE)]
    return out
def _planners(T): return [getattr(T.robot, n).__dict__.get(k) for n in ("left_planner", "right_planner") if hasattr(T.robot, n) for k in ("motion_gen", "motion_gen_batch")]
def _generators(T): return _walk([p for p in _planners(T) if p is not None], "HaltonGenerator")
def _libs(T): return _walk([p for p in _planners(T) if p is not None], "BaseSampleLib")
cpu = lambda x: x.detach().cpu().clone() if hasattr(x, "detach") else copy.deepcopy(x)


def save_rng(T=None):
    S = dict(np=np.random.get_state(), py=random.getstate())
    if "torch" in sys.modules:
        import torch
        S["torch"] = torch.get_rng_state(); S["cuda"] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else []
    if T is not None:
        if getattr(T.robot, "communication_flag", False): raise Mismatch("arm planners run in other processes: their generators cannot be saved")
        S["halton"] = [g._int_gen.get_state() for g in _generators(T)]; S["libs"] = [dict(samples=cpu(getattr(l, "samples", None)), shape=copy.deepcopy(getattr(l, "sample_shape", None)), seed=getattr(l, "seed", None)) for l in _libs(T)]
    return S


def restore_rng(S, T=None):
    np.random.set_state(S["np"]); random.setstate(S["py"])
    if "torch" in S:
        import torch
        torch.set_rng_state(S["torch"])
        if S["cuda"]: torch.cuda.set_rng_state_all(S["cuda"])
    if T is not None:
        G, L = _generators(T), _libs(T)
        if len(G) != len(S["halton"]) or len(L) != len(S["libs"]): raise Mismatch(f"cuRobo generators {len(G)}/{len(L)}, saved {len(S['halton'])}/{len(S['libs'])}")
        for g, s in zip(G, S["halton"]): g._int_gen.set_state(s)
        for l, s in zip(L, S["libs"]):
            if s["samples"] is not None: l.samples = s["samples"].to(l.tensor_args.device)
            l.sample_shape, l.seed = copy.deepcopy(s["shape"]), s["seed"]


# ------------------------------------------------------------------ cuRobo's work buffers (1.3 GB, on the GPU, never written to disk). Left-overs of earlier plans change the next plan. On with PLANNER_REF=1.
def _tensors(T):
    """every dense tensor reachable from the planners, by path"""
    import collections, torch
    seen, out, todo = set(), {}, collections.deque((f"p{k}", p) for k, p in enumerate(_planners(T)) if p is not None)
    while todo:
        n, o = todo.popleft()
        if id(o) in seen: continue
        seen.add(id(o))
        if isinstance(o, dict): todo += [(f"{n}.{k}", v) for k, v in o.items()]
        elif isinstance(o, (list, tuple)): todo += [(f"{n}[{k}]", v) for k, v in enumerate(o)]
        elif torch.is_tensor(o): out.update({n: o} if o.layout == torch.strided else {})
        elif (type(o).__module__ or "").startswith("curobo"): todo += [(f"{n}.{k}", v) for k, v in getattr(o, "__dict__", {}).items()]
    return out
def _differ(a, b):
    """names of tensors with the same shape and other content (compared in one go)"""
    import collections, torch
    G, out = collections.defaultdict(list), []
    for n in a:
        if n in b and a[n].shape == b[n].shape and a[n].dtype == b[n].dtype and a[n].device == b[n].device and a[n].numel(): G[a[n].dtype, a[n].device].append(n)
    for N in G.values():
        x, y = (torch.cat([d[n].reshape(-1) for n in N]) for d in (a, b)); at = ((x != y) & ~((x != x) & (y != y))).nonzero().reshape(-1).cpu().numpy()
        out += [N[k] for k in np.unique(np.searchsorted(np.cumsum([a[n].numel() for n in N]), at, side="right"))]
    return out
def keep_planner(ses): ses.planner_ref = {n: t.detach().clone() for n, t in _tensors(ses.sim.T).items()}
def flush_planner(ses):
    """one fixed plan of every kind for both arms: overwrites left-overs that cannot be reached from Python (inside captured GPU graphs)"""
    import sapien
    r = ses.sim.T.robot
    for arm, pl, ent in (("left", r.left_planner, r.left_entity), ("right", r.right_planner, r.right_entity)):
        q = np.zeros(len(ent.get_qpos()), np.float32); line = r.get_constraint_pose([1, 1, 1, 0, 0, 0], arm_tag=arm); p = ses.H.observe_pose(arm); near = [sapien.Pose(p[:3] + [0, .01 * k, -.05], p[3:]) for k in range(10)]
        pl.plan_path(q, near[0], arms_tag=arm); pl.plan_path(q, near[1], constraint_pose=line, arms_tag=arm); pl.plan_batch(q, near, arms_tag=arm); pl.plan_path(q, near[0], arms_tag=arm)
def reset_planner(ses):
    import torch
    now = _tensors(ses.sim.T)
    with torch.no_grad():
        for n in _differ(ses.planner_ref, now): now[n].data.copy_(ses.planner_ref[n])


# ------------------------------------------------------------------ simulator bookkeeping (success flags, counters, lamps)
def _simple(v): return isinstance(v, SIMPLE) or isinstance(v, (list, tuple)) and all(_simple(x) for x in v)
def save_task(T):
    r = T.robot
    return dict(attrs={k: copy.deepcopy(v) for k, v in vars(T).items() if _simple(v)}, keys=list(vars(T)), grip=(float(r.left_gripper_val), float(r.right_gripper_val)), ambient=_a(T.scene.ambient_light),
                lamps=[_a(l.get_color()) for l in [*T.point_light_lst, *T.direction_light_lst]])
def restore_task(T, S):
    for k in set(vars(T)) - set(S["keys"]):
        if _simple(vars(T)[k]): delattr(T, k)
    for k, v in S["attrs"].items(): setattr(T, k, copy.deepcopy(v))
    T.robot.left_gripper_val, T.robot.right_gripper_val = S["grip"]
    T.scene.set_ambient_light(S["ambient"])
    for l, c in zip([*T.point_light_lst, *T.direction_light_lst], S["lamps"]): l.set_color(c)


# ------------------------------------------------------------------ harness memory (what it believes is held, where, locks, tracked points ...)
SKIP = ("sim", "A", "_sl_pm", "_dr_pm")      # the last two: cached arm kinematics models, rebuilt on demand from the robot, cannot be copied
def _own(H): return {k: v for k, v in vars(H).items() if k not in SKIP and not callable(v)}
def save_harness(H):
    pb = sys.modules.get("perception_base")
    return dict(attrs=copy.deepcopy(_own(H)), below=set(pb._BELOW) if pb else None, table_x=copy.deepcopy(pb._TABLE_X) if pb else None)
def restore_harness(H, S):
    for k in set(_own(H)) - set(S["attrs"]): delattr(H, k)
    vars(H).update(copy.deepcopy(S["attrs"]))
    pb = sys.modules.get("perception_base")
    if pb and S["below"] is not None: pb._BELOW.clear(); pb._BELOW.update(S["below"]); pb._TABLE_X = copy.deepcopy(S["table_x"])


# ------------------------------------------------------------------ everything
def holding(H):
    h = {a: o for a, o in H.holding.items() if o}
    try: h.update({a: o for a, o in H.sim.held().items() if a not in h})
    except Exception: pass
    return h


def save(ses):
    h = holding(ses.H)
    if h: raise Holding(str(h))
    T = ses.sim.T
    if PLANNER_REF: g = save_rng(T); flush_planner(ses); keep_planner(ses); restore_rng(g, T)
    return dict(task=ses.task, episode=ses.episode, physics=save_physics(T.scene), sim=save_task(T), harness=save_harness(ses.H), talk=ses.save_talk(), rng=save_rng(T))


def restore(ses, S):
    if (ses.task, ses.episode) != (S["task"], S["episode"]): raise Mismatch("state of another episode")
    T = ses.sim.T
    restore_task(T, S["sim"]); restore_physics(T.scene, S["physics"]); (flush_physics(T.scene, S["physics"]) if PHYS_FLUSH else None); restore_harness(ses.H, S["harness"]); ses.restore_talk(S["talk"]); restore_rng(S["rng"], T)      # generators last
    if PLANNER_REF:
        flush_planner(ses)
        if getattr(ses, "planner_ref", None) is None: keep_planner(ses)      # state loaded from disk: from now on this process always starts from the same buffers
        else: reset_planner(ses)
        restore_rng(S["rng"], T)
