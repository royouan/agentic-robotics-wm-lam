"""Can the new tasks be done at all? Real LIBERO physics on the CPU: no rendering, no SAM3, no language model.
  check.py OUT [PROCESSES]     after make.py make. OUT/init/LAYOUT.npy (start states), OUT/check.json (verdict per candidate). Resumable
Every layout: 30 start states 10-39 whose things stand still, upright, on the table and touch nothing else.
Every candidate: (a) no part of the goal is true in any of its 30 start states; (b) the goal state is built by hand (joints set, things put there) and must still satisfy LIBERO's predicate after 1 s and 2 s.
(b) shows that the goal is possible for the things, not that the robot can get there."""
import json, multiprocessing as mp, os, re, sys, traceback
os.environ.setdefault("MUJOCO_GL", "disabled"); [os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")]
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, D + "/../branch"]
import branch as B, make as M

SEED, SETTLE, TRIES = 1, 32, 150                            # SCENE_SEED of the runs, settling steps of the harness, draws for 30 good start states
IDLE = np.r_[np.zeros(6), -1.0]


def env(f):
    """as LiberoEnv: seed, build, reset. Fixture positions come from the seed and not from the saved state, so they are the ones of the later runs"""
    root = os.path.dirname(os.path.dirname(M.SIM)); sys.path.insert(0, root) if root not in sys.path else None
    from adapter.libero.adapter import use_repo_libero
    use_repo_libero()
    from libero.libero.envs.env_wrapper import ControlEnv
    np.random.seed(SEED); e = ControlEnv(bddl_file_name=f, has_offscreen_renderer=False, use_camera_obs=False, camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=128, camera_widths=128, horizon=300000); e.reset(); return e


def settle(e, s, n=SETTLE):
    e.set_init_state(s); [e.step(IDLE) for _ in range(n)]


def owner(p):
    """geom -> thing it belongs to (loose thing, fixture, 'robot' or 'table')"""
    m = p.sim.model._model; root = {p.obj_body_id[n]: n for n in p.obj_body_id}; out = {}
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        while b > 0 and b not in root: nm = m.body(b).name; b = m.body_parentid[b] if not nm.startswith(("robot", "gripper", "mount")) else -1
        out[g] = "robot" if b == -1 else root.get(b, "table")
    return out


def pose(p, n): i = p.obj_body_id[n]; return p.sim.data.body_xpos[i].copy(), p.sim.data.body_xmat[i].reshape(3, 3).copy()


def standing(p, own, at, start, on):
    """'' if everything stands where it was put"""
    d = p.sim.data._data; loose = set(p.objects_dict)
    for n in loose:
        x, R = pose(p, n); i = p.sim.model.get_joint_qvel_addr(p.objects_dict[n].joints[-1])[0]
        if np.hypot(*(x - at[n][0])[:2]) > 0.02: return n + " slid"
        if (R @ at[n][1].T).trace() < 1 + 2 * np.cos(np.radians(15)): return n + " tipped over"
        if x[2] < p.workspace_offset[2] - 0.03: return n + " fell off"
        if np.linalg.norm(p.sim.data.qvel[i:i + 3]) > 0.02: return n + " still moving"
    for c in d.contact[:d.ncon]:
        a, b = sorted((own[c.geom1], own[c.geom2]))
        if a != b and "table" not in (a, b) and c.dist < 0 and (a in loose or b in loose) and {a, b} not in on: return f"{a} touches {b}"
    return ""


def draw(p):
    """new start positions from LIBERO's own samplers, fixtures left where the seed put them"""
    q = p.placement_initializer.sample(); q = p.conditional_placement_initializer.sample(p.sim, q); q = p.conditional_placement_on_objects_initializer.sample(q)
    for x, r, o in q.values():
        if o.name not in p.fixtures_dict: p.sim.data.set_joint_qpos(o.joints[-1], np.r_[x, r])


def layout(a):
    out, ln, lay, f = a; o = f"{out}/init/{ln}.npy"
    if os.path.exists(o): return ln, "ok", {}
    try:
        t = M.read(f); e = env(f); p = e.env; own = owner(p); X, why = [], {}; on = [{s[1], M.kind(t, s[2])[0]} for s in t["init"] if len(s) == 3 and M.kind(t, s[2])[0] not in (None,) and not M.kind(t, s[2])[1].endswith("table")]
        base = e.get_sim_state().copy(); from libero.libero.envs.utils import rectangle2xyrange
        old = list(np.asarray(B_load(f"{M.SIM}/init_files/libero_90/{lay['name']}.pruned_init"))[B.LO:B.HI + 1]) if not lay["moved"] else None
        for k in range(TRIES):
            if len(X) == B.HI - B.LO + 1: break
            if old is not None:
                if k >= len(old): break
                s = old[k]
            else:
                e.set_state(base); p.sim.forward()
                try: draw(p)
                except Exception as x:
                    if type(x).__name__ != "RandomizationError": raise
                    why["no room"] = why.get("no room", 0) + 1; continue
                p.sim.forward(); s = e.get_sim_state().copy()
            e.set_state(s); p.sim.forward(); at = {n: pose(p, n) for n in p.objects_dict}; settle(e, s); w = standing(p, own, at, s, on)
            if w: why[w] = why.get(w, 0) + 1
            if not w or old is not None: X.append(s)          # LIBERO's own states are kept as they are
        if len(X) < B.HI - B.LO + 1: return ln, "layout: fewer than 30 good start states", why
        os.makedirs(out + "/init", exist_ok=True); np.save(o + ".tmp.npy", np.r_[np.full((B.LO, len(X[0])), np.nan), np.array(X)]); os.replace(o + ".tmp.npy", o); return ln, "ok", why
    except Exception: return ln, "error: " + traceback.format_exc()[-400:], {}


def B_load(f):
    try: import torch
    except ImportError: import pickle, zipfile; z = zipfile.ZipFile(f); return pickle.loads(z.read(next(n for n in z.namelist() if n.endswith("data.pkl"))))
    try: return torch.load(f, weights_only=False)
    except TypeError: return torch.load(f)


# ---------------------------------------------------------------- the goal state, built by hand
def extent(p, own, n):
    """lowest and highest point of a thing, from its collision shapes"""
    m, d = p.sim.model._model, p.sim.data._data; Z = []
    for g in (g for g, o in own.items() if o == n and (m.geom_contype[g] or m.geom_conaffinity[g])):
        R, x, s, k = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g], m.geom_type[g]
        if k == 7: i = m.geom_dataid[g]; Z += [(m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]] @ R[2] + x[2])]
        else: h = abs(R[2]) @ s if k == 6 else abs(R[2, 2]) * s[1] + s[0] if k == 3 else abs(R[2, 2]) * s[1] + np.sqrt(max(0, 1 - R[2, 2] ** 2)) * s[0] if k == 5 else s[0]; Z += [np.array([x[2] - h, x[2] + h])]
    Z = np.concatenate(Z); return Z.min(), Z.max()


def quat(ax, deg): a = np.radians(deg) / 2; return np.r_[np.cos(a), np.sin(a) * np.array(ax, float)]
def mul(a, b): w, x, y, z = a; q, r, s, t = b; return np.array([w * q - x * r - y * s - z * t, w * r + x * q + y * t - z * s, w * s - x * t + y * q + z * r, w * t + x * s - y * r + z * q])
TURN = [("as it stood", [1, 0, 0, 0]), ("turned", quat([0, 0, 1], 90)), ("lying", quat([1, 0, 0], 90)), ("lying", quat([0, 1, 0], 90))]


def put(p, own, g, turn, dx):
    n, target = g[1], g[2]; j = p.objects_dict[n].joints[-1]; q = p.sim.data.get_joint_qpos(j).copy(); site = p.object_sites_dict.get(target)
    if site is None: x = p.sim.data.body_xpos[p.obj_body_id[target]].copy(); z = extent(p, own, target)[1] + 0.003
    else: x = np.array(p.sim.data.get_site_xpos(target)); h = np.abs(np.array(p.sim.data.get_site_xmat(target)).reshape(3, 3) @ np.asarray(site.size, float)); z = x[2] - h[2] + 0.012 if g[0].lower() == "in" else x[2] + h[2] + 0.004
    q[:2] = x[:2] + dx; q[3:] = mul(turn, q[3:]); q[2] += 1.0; p.sim.data.set_joint_qpos(j, q); p.sim.forward(); q[2] += z - extent(p, own, n)[0]; p.sim.data.set_joint_qpos(j, q); i = p.sim.model.get_joint_qvel_addr(j)[0]; p.sim.data.qvel[i:i + 6] = 0; p.sim.forward()


def joints(p, g):
    k = {"open": "open", "close": "close", "turnon": "turnon", "turnoff": "turnoff"}[g[0].lower()]; st = p.object_states_dict[g[1]]; s = p.object_sites_dict.get(g[1]); a = p.get_object(s.parent_name if s else g[1]).object_properties["articulation"][f"default_{k}_ranges"]; st.set_joint(float(np.mean(a))); p.sim.forward()


def unstable(p): return sum(int(w.number) for w in p.sim.data._data.warning)


def push(e, p, g):
    """close a drawer with 10 N, as a hand would: set exactly to 'closed' it springs back a few millimetres"""
    for n in p.object_sites_dict[g[1]].joints if g[1] in p.object_sites_dict else p.get_object(g[1]).joints:
        i = p.sim.model.get_joint_qvel_addr(n); a = p.get_object(p.object_sites_dict[g[1]].parent_name if g[1] in p.object_sites_dict else g[1]).object_properties["articulation"]["default_close_ranges"]
        for k in range(40): p.sim.data.qfrc_applied[i] = 10.0 * np.sign(np.mean(a) - p.sim.data.get_joint_qpos(n)) if k < 30 else 0.0; e.step(IDLE)


def possible(e, p, own, s, goal):
    """'' + how, or the parts that never came true"""
    J, T = [g for g in goal if len(g) == 2], [g for g in goal if len(g) == 3]; best = goal; same = len(T) == 2 and T[0][2] == T[1][2]
    shut = [g for g in J if g[0] == "Close"]; site = p.object_sites_dict.get(T[0][2]) if T else None; long = 0 if site is None or np.asarray(site.size)[0] >= np.asarray(site.size)[1] else 1; c = np.eye(2)[long]
    for d in ((0.045, 0.07) if same else (0.0,)):
        for i, (w1, t1) in enumerate(TURN if T else TURN[:1]):
            for w2, t2 in (TURN if len(T) == 2 else [("", None)]):
                settle(e, s); [joints(p, g) for g in J if g not in shut]; w0 = unstable(p)
                if T: put(p, own, T[0], t1, -d * c)
                if len(T) == 2: put(p, own, T[1], t2, d * c)
                [push(e, p, g) for g in shut]; bad = []
                for _ in range(2): [e.step(IDLE) for _ in range(20)]; bad = bad or [g for g in goal if not p._eval_predicate([g[0].lower(), *g[1:]])]
                if unstable(p) > w0: continue               # MuJoCo reset itself: says nothing
                if not bad: return "ok", " / ".join(x for x in (w1 if T else "", w2) if x)
                best = min(best, bad, key=len)
    return "goal state impossible: " + ", ".join(sorted({re.sub(r"_\d+", "", " ".join(g)) for g in best})), ""


def cand(a):
    out, c = a; f = f"{out}/check/{c['id']}.json"
    if os.path.exists(f): return c["id"], *B.J(f)
    try:
        e = env(f"{out}/bddl/{c['id']}.bddl"); p = e.env; own = owner(p); X = np.load(f"{out}/init/{c['layout']}.npy"); r = ("ok", ""); G = [tuple(g) for g in c["goal"]]
        assert X.shape[1] == len(e.get_sim_state()), "start states do not fit this scene"
        assert sorted(map(tuple, p.parsed_problem["goal_state"])) == sorted((g[0].lower(), *g[1:]) for g in G), "goal in the file"
        for s in X[B.LO:]:
            settle(e, s); t = [g for g in G if p._eval_predicate([g[0].lower(), *g[1:]])]
            if t: r = ("already true at the start: " + ("all of it" if len(t) == len(G) else "a part"), ""); break
        if r[0] == "ok": r = possible(e, p, own, X[B.LO], G)
        B.write(f, r); return c["id"], *r
    except Exception: return c["id"], "error: " + traceback.format_exc()[-400:], ""


def main(out, par=8):
    C, L = B.J(out + "/cand.json"), B.J(out + "/layouts.json"); first = {}; [first.setdefault(c["layout"], f"{out}/bddl/{c['id']}.bddl") for c in C]; V, H, W = {}, {}, {}
    with mp.get_context("spawn").Pool(int(par), maxtasksperchild=20) as P:
        for ln, r, w in P.imap_unordered(layout, [(out, k, L[k], f) for k, f in first.items()]): V[ln] = r; W[ln] = w
        print("layouts", len(V), "good", sum(v == "ok" for v in V.values()), flush=True); R = {c["id"]: V[c["layout"]] for c in C if V[c["layout"]] != "ok"}
        for i, (n, r, h) in enumerate(P.imap_unordered(cand, [(out, c) for c in C if V[c["layout"]] == "ok"])): R[n] = r; H[n] = h; (i + 1) % 100 or print(i + 1, "candidates", flush=True)
    B.write(out + "/check.json", dict(cand=R, how=H, layout=V, rejected_draws=W)); import collections; k = collections.Counter(r.split(": ")[0] if r.startswith("error") else r for r in R.values()); print(len(R), "candidates"); [print(f"{v:6d}  {x}") for x, v in k.most_common(40)]
    e = [r for r in [*R.values(), *V.values()] if r.startswith("error")]; e and print(e[0])


if __name__ == "__main__": main(*sys.argv[1:])
