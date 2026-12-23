"""Microgravity variant of the Guava scenes (MuJoCo), switched by environment variables.

MICROG=0|still|drift   0 = Earth (default); still = gravity off after the normal settle, objects start at rest;
                       drift = gravity off and every free object gets a small random start velocity.
MICROG_TAU (s)         e-folding time of the weak drag on free objects (default 4).
MICROG_V0 (m/s)        start speed for drift (default 0.02).
MICROG_NOTE=0|1        append a one-line note about microgravity to the task instruction (default 1).
MICROG_AUDIT_STEPS     settle steps per post-stop audit (3 audits, all tasks) so that drift after `done` counts.
Receptacles and fixtures (bins, cabinet) are anchored to the station, as they would be in orbit.
"""
import os
import numpy as np
import mujoco

ANCHOR = {"bin_root", "cabinet_main"}
NOTE = ("Environment: this robot works in microgravity on a space station. Objects do not fall; anything that is "
        "released, pushed or bumped keeps drifting slowly until it is stopped. The bins and the cabinet are fixed.")
_orig = {}


def mode():
    return os.environ.get("MICROG", "0")


def note():
    return NOTE if mode() != "0" and os.environ.get("MICROG_NOTE", "1") == "1" else ""


def audit_steps():
    return int(os.environ.get("MICROG_AUDIT_STEPS", "40")) if mode() != "0" else None


def _handles(engine):
    sim = engine.env.rob.sim
    return sim.model._model, sim.data._data


def restore(engine):
    """Put Earth gravity and the original damping back (called before every reset)."""
    m, _ = _handles(engine)
    o = _orig.get(id(m))
    if o is not None:
        m.opt.gravity[:] = o["g"]
        m.dof_damping[:] = o["damp"]


def apply(engine, seed):
    m, d = _handles(engine)
    _orig.setdefault(id(m), {"g": m.opt.gravity.copy(), "damp": m.dof_damping.copy()})
    if mode() == "0":
        return None
    tau = float(os.environ.get("MICROG_TAU", "4"))
    v0 = float(os.environ.get("MICROG_V0", "0.02"))
    rng = np.random.default_rng(int(seed) + 7919)
    m.opt.gravity[:] = 0.0
    info = []
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        b = int(m.jnt_bodyid[j]); name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b); a = int(m.jnt_dofadr[j])
        if name in ANCHOR:
            m.dof_damping[a:a + 6] = 1e5            # effectively bolted down
            d.qvel[a:a + 6] = 0.0
            info.append({"body": name, "anchored": True})
            continue
        mass = max(float(m.body_subtreemass[b]), 1e-4)
        inert = max(float(np.mean(m.body_inertia[b])), 1e-8)
        m.dof_damping[a:a + 3] = mass / tau
        m.dof_damping[a + 3:a + 6] = inert / tau
        v = np.zeros(6)
        if mode() == "drift":
            u = rng.normal(size=3); u[2] = abs(u[2]) * 0.3; u /= np.linalg.norm(u)
            v[:3] = v0 * u
            v[3:] = rng.normal(scale=0.2, size=3)
        d.qvel[a:a + 6] = v
        info.append({"body": name, "mass": round(mass, 4), "v0": [round(x, 4) for x in v[:3]]})
    mujoco.mj_forward(m, d)
    return {"mode": mode(), "tau": tau, "v0": v0, "bodies": info}


# Scorer checks that only make sense under gravity (support / resting contact / table height). In microgravity the
# task is judged on the remaining geometric checks, at stop and at every post-stop audit.
DROP_CHECKS = {"bin_supported", "can_contacts_bin", "table_height"}


def success(state):
    if mode() == "0":
        return bool(state["success"])
    checks = (state.get("scorer_audit") or {}).get("checks") or {}
    kept = {k: v for k, v in checks.items() if k not in DROP_CHECKS}
    return bool(kept) and all(bool(v) for v in kept.values())


# Resting contact between two free objects is held by gravity alone; in microgravity it is replaced by a geometric
# check from the simulator state: the object sits on the support (bottom within 1 cm of its top, centre over it).
REST_ON = {"cube_stack_reverse": ("contact", "cubeB", "cubeA")}


def _box(m, d, prefix):
    for b in range(m.nbody):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if n.startswith(prefix):
            g = [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == b and int(m.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_BOX)]
            if g:
                half = np.max([m.geom_size[i] for i in g], axis=0)
                return np.asarray(d.xpos[b], float), half
    return None, None


def augment(state, engine, task):
    """Replace gravity-held contact checks with a geometric resting check (microgravity only); returns state."""
    if mode() == "0" or task not in REST_ON:
        return state
    key, obj, ref = REST_ON[task]
    sim = engine.env.rob.sim
    m, d = sim.model._model, sim.data._data
    (po, ho), (pr, hr) = _box(m, d, obj), _box(m, d, ref)
    checks = (state.get("scorer_audit") or {}).get("checks")
    if po is None or pr is None or checks is None:
        return state
    gap = float((po[2] - ho[2]) - (pr[2] + hr[2]))
    over = bool(np.all(np.abs(po[:2] - pr[:2]) < hr[:2]))
    checks.pop(key, None)
    checks["resting_on"] = bool(over and -0.005 <= gap <= 0.01)
    state.setdefault("microg_geom", {})["gap_cm"] = round(gap * 100, 2)
    return state
