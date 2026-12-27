"""Simulator progress per tool call for LIBERO-90. Training only: the facts go to a side file; nothing returns to the planner.
  progress.py patch  PLANNER.py       (in a copy of the harness) record EPISODE/progress.jsonl when PROGRESS=<folder of this file and branch.py>
  progress.py table  SIGNAL_DIR       coverage, and does progress agree with the official success
  progress.py adv    GROUPS.json OUT  {episode folder: [advantage of decision 0, 1, ...]} for the trainer (GROUPS as in train.py)
  progress.py points SIGNAL_DIR OUT   OUT/points.json for branch.py: calls reported OK that brought no goal progress
Line 0 of progress.jsonl is the start; line i+1 is the state after call i. Only raw facts are stored, so phi can change without new episodes."""
import collections, json, math, os, random, sys
import numpy as np
import branch as B

BETA, GAMMA, EPS = 0.5, 0.6, 0.02      # weight of progress next to success; discount per acting call; smallest change that counts
clip = lambda x: min(1.0, max(0.0, x))


# ---------------------------------------------------------------- facts from the simulator (e = the LIBERO problem, LiberoEnv.env.env)
def gap(e, p, obj, target, at=None):
    """metres until the geometric part of LIBERO's in / on test holds (0 = holds); same boxes as SiteObject.in_box / under and ObjectState.check_ontop. at: take the region at this position instead"""
    x = np.array(e.sim.data.body_xpos[e.obj_body_id[obj]])
    if target not in e.object_sites_dict:
        v = x - e.sim.data.body_xpos[e.obj_body_id[target]]
        return math.hypot(max(0.0, math.hypot(v[0], v[1]) - 0.03), max(0.0, -v[2]))
    s = np.asarray(e.object_sites_dict[target].size, float); M = np.array(e.sim.data.get_site_xmat(target)).reshape(3, 3); v = x - (e.sim.data.get_site_xpos(target) if at is None else at)
    if p == "in": h = np.abs(M @ s); lo, hi = -h - [0, 0, 0.01], h
    else: v = M @ v; lo, hi = np.array([-s[0], -s[1], s[2] - 0.005]), np.array([s[0], s[1], s[2] + 0.10])
    return float(np.linalg.norm(np.maximum(0, np.maximum(lo - v, v - hi))))


def joint(e, p, name):
    """joint value and the value where open / close / turnon / turnoff becomes true"""
    s = e.object_sites_dict.get(name); a = e.get_object(s.parent_name if s else name).object_properties["articulation"]
    k = {"open": "open", "close": "close", "turnon": "turnon", "turnoff": "turnoff"}; o = {"open": "close", "close": "open", "turnon": "turnoff", "turnoff": "turnon"}
    far = float(np.mean(a[f"default_{o[p]}_ranges"])); goal = min(a[f"default_{k[p]}_ranges"], key=lambda v: abs(v - far))
    q = [float(e.sim.data.qpos[i]) for i in map(e.sim.model.get_joint_qpos_addr, (s or e.get_object(name)).joints) if not isinstance(i, tuple)]
    return (min if p in ("open", "turnon") else max)(q, key=lambda v: abs(v - goal)), float(goal)      # LIBERO: any joint open, all joints closed


def drawers(e):
    """start positions of goal regions that move with a joint"""
    return {s[-1]: np.array(e.sim.data.get_site_xpos(s[-1])) for s in e.parsed_problem["goal_state"] if s[-1] in e.object_sites_dict and e.object_sites_dict[s[-1]].joints}


def snapshot(e, start={}):
    G = []
    for s in e.parsed_problem["goal_state"]:
        p = s[0].lower(); g = dict(goal=[p, *s[1:]], ok=bool(e._eval_predicate(s)))
        if p in ("in", "on"): g["cm"] = 100 * max(gap(e, p, s[1], s[2]), gap(e, p, s[1], s[2], start.get(s[2])))      # a drawer pushed towards the object is no progress of the object
        else: g["q"], g["q_goal"] = joint(e, p, s[1])
        if s[-1] in e.object_sites_dict: g["parent"] = e.object_sites_dict[s[-1]].parent_name
        G.append(g)
    return dict(goals=G, held=[n for D in (e.objects_dict, e.fixtures_dict) for n, m in D.items() if e._check_grasp(e.robots[0].gripper, m)])


def attach(D, H):
    """called at the start of run_loop. Refuses everything but training states of LIBERO-90, so an evaluation with PROGRESS set stops at once"""
    if D.env.suite_name != "libero_90": raise ValueError(f"progress is for LIBERO-90 training only, not {D.env.suite_name}")
    B.check_state(D.env.seed); e, call0, depth = D.env.env.env, H.call, [0]; start = drawers(e); f = open(D.folder / "progress.jsonl", "w")
    def put():
        try: r = snapshot(e, start)
        except Exception as x: r = dict(error=f"{type(x).__name__}: {x}")       # must never change what the planner gets
        f.write(json.dumps(r) + "\n"); f.flush()
    def call(name, args):
        depth[0] += 1                                                            # some tools call other tools: only the planner's call counts
        try: return call0(name, args)
        finally:
            depth[0] -= 1
            if not depth[0]: put()
    put(); H.call = call


def patch(f):
    s = open(f).read(); a = '    S = {"msgs": [{"role": "system", "content": D.system}], "steps": []'; assert s.count(a) == 1 and "PROGRESS" not in s
    open(f, "w").write(s.replace(a, '    if os.environ.get("PROGRESS"):\n        sys.path.insert(0, os.environ["PROGRESS"]); import progress; progress.attach(D, H)\n' + a))


# ---------------------------------------------------------------- progress (offline)
def phi(s, s0):
    """0..1, mean over the goal predicates. in / on: 1 if true, else 0.5 x share of the distance covered + 0.25 if the object is held. joints: 0.9 x share of the way"""
    V = []; todo = {g["goal"][2] for g in s["goals"] if g["goal"][0] == "in" and not g["ok"]}
    for g, g0 in zip(s["goals"], s0["goals"]):
        if g["goal"][0] == "close" and g["goal"][1] in todo: v = 0.0             # closing the drawer before the object is inside is no progress
        elif g["ok"]: v = 1.0
        elif "cm" in g: v = 0.5 * clip(1 - g["cm"] / max(g0["cm"], 5)) + 0.25 * (g["goal"][1] in s["held"])
        else: v = 0.0 if g0["ok"] or abs(g["q_goal"] - g0["q"]) < 1e-6 else 0.9 * clip((g["q"] - g0["q"]) / (g["q_goal"] - g0["q"]))
        V.append(v)
    return sum(V) / len(V)


def wanted(s):
    """objects and fixtures of the goals that are still open"""
    return {x for g in s["goals"] if not g["ok"] for x in ([g["goal"][1]] if "cm" in g else [g["goal"][1], g.get("parent")]) if x}


def stage(s):
    h = "none" if not s["held"] else "goal" if wanted(s) & set(s["held"]) else "other"
    return tuple(g["ok"] for g in s["goals"]), h


def keys(st, S):
    """stage before each call + acting calls made since that stage began, so that identical attempts are compared call by call"""
    K, last, n = [], None, 0
    for t, s in enumerate(st):
        x = stage(S[t]); n = 0 if x != last else n; K.append((x, n)); last = x; n += s["call"]["name"] not in B.LOOK
    return K


def load(d):
    """steps with a call, and the states around them; None if the record is incomplete"""
    if not os.path.exists(d + "/progress.jsonl"): return None
    st, S = B.steps_of(d), [json.loads(l) for l in open(d + "/progress.jsonl")]
    return None if len(S) != len(st) + 1 or any("error" in s for s in S) else (st, S)


def to_go(ph, acting):
    """g_t = (phi_t+1 - phi_t) + GAMMA^[call t acts] g_t+1. With GAMMA = 1 this is phi_end - phi_t: it telescopes and says nothing about call t.
    Below 1 it is progress soon after the call. Looking (locate, inspect, verify) is free: the next acting call's progress counts in full"""
    g, G = 0.0, []
    for t in reversed(range(len(acting))): g = ph[t + 1] - ph[t] + (GAMMA if acting[t] else 1.0) * g; G.append(g)
    return G[::-1]


def advantages(dirs):
    """one group = attempts at one state. Success advantage as in train.py + BETA x (progress to go - mean of the group at the same key).
    The key is read before the call, so the baseline does not depend on the call except through its own share of the mean"""
    R = [B.J(d + "/result.json") for d in dirs]; L = [load(d) for d in dirs]
    if any(r.get("infra_error") for r in R) or None in L: return None
    x = [float(B.strict(r)) for r in R]; m = sum(x) / len(x); sd = (sum((v - m) ** 2 for v in x) / max(1, len(x) - 1)) ** 0.5
    K = [keys(*l) for l in L]; G, W = [], collections.defaultdict(lambda: collections.defaultdict(list))
    for i, (st, S) in enumerate(L):
        G.append(to_go([phi(s, S[0]) for s in S], [s["call"]["name"] not in B.LOOK for s in st])); [W[K[i][t]][i].append(g) for t, g in enumerate(G[i])]
    mean = {k: sum(sum(v) / len(v) for v in e.values()) / len(e) for k, e in W.items() if len(e) > 1}      # every episode counts once; one episode alone has nothing to compare with
    Z = [[g - mean[k] if k in mean else 0.0 for g, k in zip(G[i], K[i])] for i in range(len(L))]
    n = sum(map(len, Z)); s = max(0.1, (sum(z * z for q in Z for z in q) / max(1, n)) ** 0.5)
    return {d: [(x[i] - m) / (sd + 1e-6) + BETA * max(-2, min(2, z / s)) for z in Z[i]] for i, d in enumerate(dirs)}


def suspicious(c, r, a, b, s0):
    """a, b = state before and after. Why a call that was reported OK did not help, else None"""
    r = r or {}; n = c["name"]; goal = wanted(a); ok = r.get("all_pass") if n == "done" else r.get("code") == "OK" and r.get("ok") is not False
    if not ok or n in B.LOOK + ("give_up", "home"): return None
    if n == "done": return None if all(g["ok"] for g in b["goals"]) else "done accepted, goal not reached"
    if any(g["ok"] and not h["ok"] for g, h in zip(a["goals"], b["goals"])): return "a reached goal was undone"
    if n == "grasp": return None if goal & set(b["held"]) else f"grasped {'another object' if b['held'] else 'nothing'}"
    if goal & set(a["held"]) & wanted(b) - set(b["held"]) and any("cm" in g and g["goal"][1] in a["held"] and not g["ok"] for g in b["goals"]): return "goal object left outside the goal"
    if n in ("place", "push", "carry") and phi(b, s0) - phi(a, s0) <= EPS: return "no goal progress"
    return None                                                                  # lift, move, twist, release may prepare the next call


# ---------------------------------------------------------------- commands
def points(sig, out):
    """at most one point per state: one attempt is drawn first, the state is classified by the others (as branch.pick_head), and the point is its first suspicious call.
    The recorded call is chosen BECAUSE it went badly, so 'selected - recorded' is too high here: compare with fresh draws of the policy"""
    P, why, seen, N = [], collections.Counter(), collections.Counter(), collections.Counter()
    for k, v in sorted(B.by_state(sig).items()):
        if len(v) < 2 or int(k[1:].split("_s")[0]) in B.dev_tasks(): continue
        d = random.Random(k).choice(v)[0]; o = [y for x, y in v if x != d]; c = "fail" if not any(o) else "success" if all(o) else "mixed"; N[c] += 1
        x = load(d); seen["complete" if x else "no complete record"] += 1
        if not x: continue
        st, S = x; t, w = next(((t, w) for t in range(len(st)) if (w := suspicious(st[t]["call"], st[t].get("result"), S[t], S[t + 1], S[0]))), (None, None))
        if t is None or t > 20 or int(B.TIME.search(st[t]["obs_text"]).group(1)) > 225: continue
        why[w] += 1; P.append(dict(id=f"{k}_k{t}", state=k, task=k[1:].split("_s")[0], seed=B.check_state(k.split("_s")[1]), step=t, base=d, siblings=[d], group=c, tool=st[t]["call"]["name"], reason=w))
    B.write(out + "/groups.json", dict(N)); B.write(out + "/points.json", P); print(len(P), "points", dict(why), "drawn attempts", dict(seen)); return P


def table(sig):
    n, C = collections.Counter(), collections.defaultdict(list)
    for k, v in B.by_state(sig).items():
        for d, o in v:
            x = load(d); n["episodes"] += 1
            if not x: n["no complete record"] += 1; continue
            S = x[1]; r = B.J(d + "/result.json"); n["goals all true = official success"] += all(g["ok"] for g in S[-1]["goals"]) == bool(r["success"]); C[o].append(phi(S[-1], S[0]) - phi(S[0], S[0]))
    print(dict(n)); [print("strict success" if o else "failure", len(v), f"mean progress {sum(v) / len(v):.2f}") for o, v in C.items()]


def adv(groups, out):
    A, lost = {}, 0
    for g in B.J(groups): x = advantages(g); lost += x is None; A.update(x or {})
    B.write(out, A); print(len(A), "episodes,", lost, "groups dropped (incomplete record or server error)")


if __name__ == "__main__": dict(patch=patch, table=table, adv=adv, points=points)[sys.argv[1]](*sys.argv[2:])
