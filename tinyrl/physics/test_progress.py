"""python -m unittest test_progress   (Python 3.11, numpy). A fake LIBERO problem; the in_box / under / check_ontop code, the 90 BDDL files, run_loop and branch.py are the real ones"""
import ast, collections, glob, io, json, math, os, random, re, shutil, sys, tempfile, types, unittest
from contextlib import redirect_stdout
from pathlib import Path
H = os.path.dirname(os.path.abspath(__file__)); R = os.environ["TEST_DATA"]; L = R + "/libero/LIBERO/libero/libero"
sys.path[:0] = [H, H + "/../branch"]; os.environ.setdefault("REPO_DIR", R + "/repo_fast"); os.environ.update(ROLL_T="1.0", BRANCH_URL="http://fake")
import numpy as np, branch as B, fakes, progress as G


def real(file, cls, *names):
    """the named methods of a LIBERO class, without importing robosuite"""
    c = next(n for n in ast.parse(open(f"{L}/envs/{file}").read()).body if isinstance(n, ast.ClassDef) and n.name == cls); ns = {"np": np}
    exec(compile(ast.Module([n for n in c.body if isinstance(n, ast.FunctionDef) and n.name in names], []), file, "exec"), ns); return [ns[n] for n in names]


IN_BOX, UNDER = real("objects/site_object.py", "SiteObject", "in_box", "under"); ONTOP, = real("object_states/base_object_states.py", "ObjectState", "check_ontop")


def goals(f):
    st = [[]]
    for w in re.findall(r"[()]|[^\s()]+", open(f).read().lower()):
        if w == "(": st.append([])
        elif w == ")": x = st.pop(); st[-1].append(x)
        else: st[-1].append(w)
    d = {x[0]: x[1:] for x in st[0][0] if isinstance(x, list)}; return d[":goal"][0][1:], [y for x in d[":objects"] + d[":fixtures"] for y in [x] if y != "-"]


class Problem:
    """bowl, pudding, plate and a cabinet with one drawer; numbers of the real wooden cabinet (open below -0.14, closed above 0)"""
    def __init__(self, goal):
        self.parsed_problem = {"goal_state": goal}; self.pos = {"bowl": np.array([0.4, 0.2, 0.0]), "pudding": np.array([0.4, -0.2, 0.0]), "plate": np.array([0.7, 0.2, 0.0]), "cab": np.array([0.6, -0.3, 0.0])}
        self.q, self.held = -0.15, None; self.robots = [types.SimpleNamespace(gripper="g")]; self.obj_body_id = {n: n for n in self.pos}
        art = dict(default_open_ranges=[-0.16, -0.14], default_close_ranges=[0.0, 0.005]); N = types.SimpleNamespace
        self.objects_dict = {n: N(n=n, joints=[]) for n in ("bowl", "pudding", "plate")}; self.fixtures_dict = {"cab": N(n="cab", joints=["j"], object_properties={"articulation": art})}
        self.object_sites_dict = {"cab_top_region": N(size=[0.1, 0.08, 0.03], parent_name="cab", joints=["j"]), "cab_top_side": N(size=[0.12, 0.09, 0.0015], parent_name="cab", joints=[])}
        me = self
        class Data:
            body_xpos = property(lambda s: me.pos); qpos = property(lambda s: [me.q])
            def get_site_xpos(s, n): return me.pos["cab"] + ([0, 0.15 + me.q, 0.1] if n == "cab_top_region" else [0, 0, 0.22])
            def get_site_xmat(s, n): return np.eye(3)
        self.sim = N(data=Data(), model=N(get_joint_qpos_addr=lambda j: 0))
    def get_object(self, n): return {**self.fixtures_dict, **self.objects_dict}[n]
    def _check_grasp(self, g, m): return m.n == self.held
    def _eval_predicate(self, s):
        if s[0] == "open": return self.q < -0.14
        if s[0] == "close": return self.q > 0.0
        return self.held != s[1] and G.gap(self, *s) == 0
    def ok(self): return all(self._eval_predicate(s) for s in self.parsed_problem["goal_state"])


GOAL = [["in", "bowl", "cab_top_region"], ["close", "cab_top_region"]]
def act(e, n, a):
    """fake tools; like the real ones they report what they believe, not what is true"""
    inside = e.sim.data.get_site_xpos("cab_top_region")
    if n == "grasp": e.held = a["object"]; return dict(code="OK", ok=True)
    if n == "lift": e.pos[e.held][2] += 0.05; return dict(code="OK")
    if n == "place": e.pos[e.held] = inside + [a.get("off", 0), 0, 0]; e.held = None; return dict(code="OK", ok=True)
    if n == "push":
        for o in ("bowl", "pudding"): e.pos[o][1] += (a["q"] - e.q) * (G.gap(e, "in", o, "cab_top_region") == 0)      # the drawer takes along what is inside
        e.q = a["q"]; return dict(code="OK", ok=True)
    if n == "done": return dict(all_pass=True, checks=[])
    return dict(code="OK")
def play(calls, goal=GOAL):
    e = Problem(goal); z = G.drawers(e); S = [G.snapshot(e, z)]; st = []
    for n, a in calls: st.append(dict(call=dict(name=n, arguments=a), result=act(e, n, a), obs_text="Time used: 9/450")); S.append(json.loads(json.dumps(G.snapshot(e, z))))
    return st, S, e
def save(d, st, S, ok): B.write(d + "/result.json", dict(success=ok, end_reason="model_done", infra_error=None)); B.write(d + "/episode.json", dict(steps=st)); Path(d + "/progress.jsonl").write_text("".join(json.dumps(s) + "\n" for s in S))
def record(d, calls): st, S, e = play(calls); save(d, st, S, e.ok()); return d
look, g_, lift, put, shut, done = ("locate", {}), ("grasp", dict(object="bowl")), ("lift", {}), ("place", {}), ("push", dict(q=0.003)), ("done", {})
wrong, miss = ("grasp", dict(object="pudding")), ("place", dict(off=0.14))
GOOD = [look, g_, lift, put, shut, done]


class Facts(unittest.TestCase):
    def test_zero_distance_is_liberos_own_test(self):
        """20000 random poses against the real in_box, under and check_ontop"""
        r = np.random.default_rng(0); n = collections.Counter(); e = Problem(GOAL)
        for _ in range(20000):
            a = r.choice([0, np.pi / 2, np.pi, r.uniform(0, 6)]); c, s = np.cos(a), np.sin(a); M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ (np.eye(3) if r.random() < .5 else np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])); size = r.uniform(0.01, 0.12, 3)
            e.object_sites_dict["z"] = o = types.SimpleNamespace(size=size); p = r.uniform(-0.15, 0.15, 3); e.sim.data.__class__.get_site_xpos = lambda s, n: np.zeros(3); e.sim.data.__class__.get_site_xmat = lambda s, n, M=M: M
            e.pos["bowl"] = p; q = r.uniform(-0.06, 0.06, 3); e.pos["plate"] = q
            for kind, f in (("in", IN_BOX), ("on", UNDER)): t = bool(f(o, np.zeros(3), M, p)); n[kind, t] += 1; self.assertEqual(G.gap(e, kind, "bowl", "z") == 0, t)
            e.pos["bowl"] = p / 3; me = types.SimpleNamespace(env=e, object_name="plate", check_contact=lambda o: True)
            t = bool(ONTOP(me, types.SimpleNamespace(object_name="bowl"))); n["ontop", t] += 1; self.assertEqual(G.gap(e, "on", "bowl", "plate") == 0, t)
        self.assertGreater(min(n.values()), 100); print("\nLIBERO tests, true/false cases:", dict(n))

    def test_all_90_goals_are_covered(self):
        F = glob.glob(R + "/libero/motormind/sim/libero/bddl_files/libero_90/*.bddl"); self.assertEqual(len(F), 90); c = collections.Counter()
        for f in F:
            for g in goals(f)[0]: c[g[0]] += 1; self.assertEqual(len(g), 3 if g[0] in ("in", "on") else 2); self.assertIn(g[0], ("in", "on", "open", "close", "turnon", "turnoff"))
        print("\ngoal predicates:", dict(c))

    def test_joint_limits_of_every_articulated_object(self):
        """the goal value sits exactly where the real is_open / is_close / turn_on / turn_off flips"""
        n = 0
        for c in ast.parse(open(L + "/envs/objects/articulated_objects.py").read()).body:
            if not isinstance(c, ast.ClassDef) or c.name not in ("Microwave", "WoodenCabinet", "WhiteCabinet", "FlatStove"): continue
            art = {k.targets[0].slice.value: ast.literal_eval(k.value) for f in c.body if f.name == "__init__" for k in f.body if isinstance(k, ast.Assign) and isinstance(k.targets[0], ast.Subscript) and isinstance(k.targets[0].slice, ast.Constant) and "range" in str(k.targets[0].slice.value)}
            for p, m in (("open", "is_open"), ("close", "is_close"), ("turnon", "turn_on"), ("turnoff", "turn_off")):
                if m not in [f.name for f in c.body]: continue
                f, = real("objects/articulated_objects.py", c.name, m); e = Problem(GOAL); me = types.SimpleNamespace(object_properties={"articulation": art, "vis_site_names": {}}, naming_prefix="", joints=["j"]); e.fixtures_dict["x"] = me; t = G.joint(e, p, "x")[1]
                self.assertNotEqual(bool(f(me, t - 1e-4)), bool(f(me, t + 1e-4)), (c.name, p)); n += 1
        self.assertEqual(n, 8)


class Phi(unittest.TestCase):
    def test_order(self):
        st, S, e = play(GOOD); p = [G.phi(s, S[0]) for s in S]; print("\nphi after each call:", [round(x, 2) for x in p]); self.assertTrue(e.ok()); self.assertEqual(p[-1], 1.0); self.assertGreater(p[2], p[1]); self.assertGreater(p[4], p[3]); self.assertGreater(p[5], p[4])
        _, S, _ = play([shut]); self.assertEqual(G.phi(S[1], S[0]), G.phi(S[0], S[0]))            # drawer closed too early
        _, S, _ = play([wrong]); self.assertEqual(G.phi(S[1], S[0]), G.phi(S[0], S[0])); self.assertEqual(G.stage(S[1])[1], "other")
        _, S, _ = play([("push", dict(q=-0.07)), ("push", dict(q=0.004))], [["close", "cab_top_region"]]); a, b, c = [G.phi(s, S[0]) for s in S]; self.assertTrue(a == 0 < b < c == 1)

    def test_reward_to_go(self):
        ph, act_ = [0, .25, 0, .25, .5, 1], [True] * 5; T = [b - a for a, b in zip(ph, ph[1:])]; self.assertAlmostEqual(sum(T), ph[-1] - ph[0])
        g, G.GAMMA = G.GAMMA, 1.0
        try: x = G.to_go(ph, act_)
        finally: G.GAMMA = g
        [self.assertAlmostEqual(v, ph[-1] - ph[t]) for t, v in enumerate(x)]                      # undiscounted: depends on the state before the call only
        other = [0, .25, .5, .5, .5, 1]; a, b = G.to_go(ph, act_), G.to_go(other, act_)
        self.assertLess(a[1], b[1]); self.assertLess(a[1], a[0])                                   # same start, same end, same total; the call that dropped the object scores lower
        self.assertEqual(G.to_go([0, 0, 0, .5], [False, False, True]), [.5, .5, .5])               # looking first costs nothing

    def test_going_in_circles_does_not_pay(self):
        """grasp and drop three times, then do it right: the circles score below a straight attempt at the same stage"""
        d = tempfile.mkdtemp(); drop = ("place", dict(off=0.0)); D = [record(f"{d}/{i}", c) for i, c in enumerate(([look, g_, put, shut, done], [look, g_, miss, g_, miss, g_, put, shut, done], [look, wrong, done]))]
        A = G.advantages(D); shutil.rmtree(d); a, b, c = [A[x] for x in D]; print("\nadvantages: straight", np.round(a, 2), "circles", np.round(b, 2), "wrong object", np.round(c, 2))
        self.assertGreater(a[1], b[1]); self.assertGreater(a[2], b[2]); self.assertGreater(b[6], b[2]); self.assertLess(c[1], a[1]); self.assertGreater(len(set(np.round(b, 3))), 3)

    def test_equal_attempts_get_zero(self):
        d = tempfile.mkdtemp(); D = [record(f"{d}/{i}", GOOD) for i in range(4)]; A = G.advantages(D); shutil.rmtree(d); self.assertTrue(all(abs(v) < 1e-6 for x in A.values() for v in x))


class Points(unittest.TestCase):
    def test_reasons(self):
        def why(calls):
            st, S, _ = play(calls); return [(t, w) for t in range(len(st)) if (w := G.suspicious(st[t]["call"], st[t]["result"], S[t], S[t + 1], S[0]))]
        self.assertEqual(why(GOOD), [])
        self.assertEqual(why([look, wrong, put])[0], (1, "grasped another object")); self.assertEqual(why([g_, miss, done]), [(1, "goal object left outside the goal"), (2, "done accepted, goal not reached")])
        self.assertEqual(why([shut]), [(0, "no goal progress")]); self.assertEqual(why([g_, put, g_])[-1][1], "a reached goal was undone")
        st, S, _ = play([wrong]); self.assertIsNone(G.suspicious(st[0]["call"], dict(code="SLIPPED", ok=False), S[0], S[1], S[0]))       # reported failures are not this rule's business

    def test_points_file(self):
        d = tempfile.mkdtemp(); dev = next(iter(B.dev_tasks())); T = [x for x in range(1000, 1090) if x not in B.dev_tasks()][:30]
        for i, c in enumerate(([look, wrong, done], [look, g_, miss, done], [look, wrong, put], GOOD)):
            for k in T + [dev]: record(f"{d}/s/r{i}/t{k}_s10", c)
        o = io.StringIO()
        with redirect_stdout(o): P = G.points(d + "/s", d + "/o"); G.table(d + "/s")
        print("\n" + o.getvalue()); self.assertTrue(10 < len(P) < 30); self.assertNotIn(str(dev), [p["task"] for p in P]); p = P[0]; t = p["task"]
        self.assertTrue(all(not q["base"].split("/")[-2] == "r3" and q["group"] == "mixed" for q in P))      # the good attempt gives no point; the other three contain it
        j = B.job(p, 1, None, "x"); self.assertEqual(len(j["rec"]), p["step"] + 1)                 # branch.py takes the point as it is
        os.remove(p["base"] + "/progress.jsonl"); self.assertIsNone(G.load(p["base"]))
        with redirect_stdout(o): B.write(d + "/g.json", [[f"{d}/s/r{i}/t{t}_s10" for i in range(4)]]); G.adv(d + "/g.json", d + "/a.json")
        self.assertEqual(B.J(d + "/a.json"), {}); shutil.rmtree(d)


class Hidden(unittest.TestCase):
    """the real run_loop, patched as on the server"""
    def run_once(self, d, on, suite="libero_90", seed=10):
        P = fakes.install(); f = d + "/planner.py"; shutil.copy(P.__file__, f); G.patch(f); s = open(f).read(); a = s.index("def run_loop("); b = s.index("\nclass ", a)
        ns = dict(P.__dict__); exec(compile(s[a:b], f, "exec"), ns); ns["chat"] = fakes.chat; fakes.LUCK.seed(1); np.random.seed(1); fakes.SEEN.clear()
        os.environ.pop("PROGRESS", None); on and os.environ.update(PROGRESS=H)
        env = fakes.Env("0", seed); env.suite_name = suite; e = Problem(GOAL); env.env = types.SimpleNamespace(env=e); o = Path(d) / f"ep{on}"; D = P.LiberoDriver(env, o); T = [0]; ns["time"] = types.SimpleNamespace(time=lambda: T.__setitem__(0, T[0] + 1) or T[0], sleep=lambda s: 0); 
        try: S = ns["run_loop"](D, fakes.Harness(D.A), "", "qwen", 1, 4096)
        finally: os.environ.pop("PROGRESS", None)
        return S, json.loads(json.dumps(fakes.SEEN)), o

    def test_planner_requests_are_identical(self):
        d = tempfile.mkdtemp(); S, a, o = self.run_once(d, True); S0, b, o0 = self.run_once(d, False); self.assertGreater(len(a), 2); self.assertEqual(a, b)
        self.assertEqual([s["result"] for s in S["steps"]], [s["result"] for s in S0["steps"]]); self.assertEqual(len((o / "progress.jsonl").read_text().splitlines()), S["n_actions"] + 1); self.assertFalse((o0 / "progress.jsonl").exists()); shutil.rmtree(d)

    def test_evaluation_is_refused(self):
        d = tempfile.mkdtemp()
        for suite, seed in (("libero_spatial", 10), ("libero_90", 3), ("libero_90", 45)):
            with self.assertRaises(ValueError): self.run_once(d, True, suite, seed)
            self.assertEqual(fakes.SEEN, [])
        shutil.rmtree(d)

    def test_a_broken_snapshot_does_not_reach_the_planner(self):
        d = tempfile.mkdtemp(); f, G.snapshot = G.snapshot, lambda *a: 1 / 0
        try: S, a, o = self.run_once(d, True)
        finally: G.snapshot = f
        _, b, _ = self.run_once(d, False); self.assertEqual(a, b); self.assertIn("error", (o / "progress.jsonl").read_text()); shutil.rmtree(d)

    def test_nested_tool_calls_count_once(self):
        d = Path(tempfile.mkdtemp()); H_ = types.SimpleNamespace(); H_.call = lambda n, a: H_.call("grasp", {}) if n == "handover" else {}; D = types.SimpleNamespace(env=types.SimpleNamespace(suite_name="libero_90", seed=10, env=types.SimpleNamespace(env=Problem(GOAL))), folder=d)
        G.attach(D, H_); H_.call("handover", {}); self.assertEqual(len((d / "progress.jsonl").read_text().splitlines()), 2); shutil.rmtree(d)


if __name__ == "__main__": unittest.main()
