"""python test_branch2.py   (Python 3.11 with numpy scipy pillow transforms3d; REPO_DIR = repo_fast). Real run_loop, replay, queue and selection; fake simulator, tools and 4B"""
import collections, io, json, os, random, re, shutil, tempfile, unittest, warnings
from contextlib import redirect_stdout
os.environ.update(ROLL_T="1.0", BRANCH_URL="http://fake", PAR="8", KEEP="1000", VS_OWN="1")
import branch2 as T, fakes2
B = T.B; STAGES = ("free", "place", "combo", "fresh"); FLAGS = ("FAKE_SLIP", "FAKE_FLAT", "FAKE_STOP", "FAKE_TOP", "FAKE_THINK")


def quiet(f, *a):
    o = io.StringIO()
    with redirect_stdout(o): f(*a)
    return o.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore", ResourceWarning); [os.environ.pop(k, None) for k in FLAGS]; self.d = tempfile.mkdtemp(); self.P = fakes2.install(); self.f, B.__file__ = B.__file__, fakes2.__file__; B.CAP = 2000; T.PLAN = 1900; B.PART = [0, 1]; self.o = self.d + "/o"
    def tearDown(self): B.__file__ = self.f; shutil.rmtree(self.d)
    def head90(self, n=6):
        """collection, pick_head and probe as in the finished experiment"""
        dev = B.dev_tasks(); K = [(t, 10 + t % 30) for t in range(1000, 1090) if t not in dev][:n]
        for t, s in K:
            for i in range(4): fakes2.fakes.episode(self.P, f"{self.d}/sig/r{i}/t{t}_s{s}", t, s, world=1)
        quiet(B.pick_head, self.d + "/sig", self.d + "/h"); quiet(B.run, self.d + "/h", "probe"); return self.d + "/h"
    def all(self, n=6, **env):
        quiet(T.pick, self.head90(n), self.o); os.environ.update(env); return "".join(quiet(T.run, self.o, s) for s in STAGES), quiet(T.head, self.o)
    def points(self): return [p for p in B.J(self.o + "/points.json") if T.two(p)]


class Pick(Base):
    def test_points(self):
        h = self.head90(8); P0 = B.J(h + "/points.json"); bad = dict(P0[0], task="1000" if 1000 in B.dev_tasks() else str(min(B.dev_tasks())), id="dev", tool="grasp"); B.write(h + "/points.json", P0 + [bad])
        t = quiet(T.pick, h, self.o); P = B.J(self.o + "/points.json"); self.assertTrue(P); self.assertNotIn("dev", [p["id"] for p in P])
        for p in P:
            self.assertEqual(p["tool"], "grasp"); own = B.steps_of(p["base"])[p["step"]]; self.assertEqual(p["grasps"][0]["raw"], own["raw"])
            if T.two(p): self.assertNotEqual(*(B.canon(s["call"]) for s in p["grasps"])); self.assertEqual(p["grasps"][1]["call"]["name"], "grasp")
        with self.assertRaises(SystemExit): T.pick(h, self.o)

    def test_no_result_is_read(self):
        """A / B results of the finished experiment may not matter: garbage there changes nothing"""
        h = self.head90(); quiet(T.pick, h, self.o)
        for p in B.J(h + "/points.json"): os.makedirs(f"{h}/ep/{p['id']}/A_c0_0"); open(f"{h}/ep/{p['id']}/A_c0_0/result.json", "w").write("not json")
        open(h + "/calls.jsonl", "w").write("not json"); quiet(T.pick, h, self.d + "/o2"); self.assertEqual(B.J(self.o + "/points.json"), B.J(self.d + "/o2/points.json"))

    def test_all_points_and_the_budget(self):
        h = self.d + "/h"; dev = B.dev_tasks(); ok = [t for t in range(1000, 1090) if t not in dev]; base = self.head90(1); p0 = B.J(base + "/points.json")[0]
        P = [dict(p0, id=f"{c}{t}_{i}", task=str(t), group=c, tool="grasp") for c, n in (("mixed", 40), ("fail", 40), ("success", 10)) for t in ok[:n] for i in range(2 if t < 1010 else 1)]
        f = f"{base}/ep/{p0['id']}/probe1/result.json"; R = B.J(f); one = [s for s in R["samples"] if B.canon(s["call"]) == B.canon(B.steps_of(p0["base"])[p0["step"]]["call"])][:1] or [None]      # every third point has one grasp
        other = dict(raw="x", reasoning=None, think="", finish_reason="stop", call=dict(name="grasp", arguments=dict(object="cup", approach="new")))
        for i, p in enumerate(P): B.write(f"{h}/ep/{p['id']}/probe1/result.json", dict(R, samples=one if i % 3 == 0 else [other]))
        B.write(h + "/points.json", P); T.PLAN = 10 ** 6; quiet(T.pick, h, self.o); Q = B.J(self.o + "/points.json"); self.assertEqual({p["id"] for p in Q}, {p["id"] for p in P})      # all of them
        T.PLAN = T.MOST * (sum(T.two(p) for p in Q if p["group"] != "success") + 3); t = quiet(T.pick, h, self.d + "/o2"); Q = B.J(self.d + "/o2/points.json"); n = collections.Counter(p["group"] for p in Q)
        self.assertEqual((n["mixed"], n["fail"]), tuple(sum(p["group"] == c for p in P) for c in T.MAIN)); self.assertLess(n["success"], sum(p["group"] == "success" for p in P)); self.assertLessEqual(sum(map(T.two, Q)) * T.MOST, T.PLAN); self.assertNotIn("WARNING", t)
        T.PLAN = 100; self.assertIn("WARNING", quiet(T.pick, h, self.d + "/o3")); self.assertEqual({p["group"] for p in B.J(self.d + "/o3/points.json")}, {"mixed", "fail"})      # main points are never left out silently


class Pipeline(Base):
    def test_all_stages(self):
        log, t = self.all(10); print("\n" + t); P = self.points(); a, b, tot = [float(re.search(x, t)[1]) for x in (r"another grasp ([+-][\d.]+) \[", r"place chosen ([+-][\d.]+) \[", r"decides\).*?two - one +([+-][\d.]+) \[")]; self.assertAlmostEqual(a + b, tot, delta=0.11); self.assertRegex(t, "interaction: (NO CLAIM|the first share)"); self.assertTrue(P); self.assertNotIn("NOT FINAL", t); self.assertIn("0 chosen anew", log)
        n = len(open(self.o + "/started.txt").readlines()); [quiet(T.run, self.o, s) for s in STAGES]; self.assertEqual(n, len(open(self.o + "/started.txt").readlines())); self.assertLessEqual(n, T.MOST * len(P))
        for p in P:
            for g in (0, 1):
                q = T.places(self.o, p, g); self.assertEqual(len(q), 2); a = p["grasps"][g]["call"]["arguments"]["approach"]
                for j in (0, 1):                                         # the combination really ran: grasp g, the look, its own place, at the recorded times
                    e = B.steps_of(T.folder(self.o, p, g, j, "combo", 0)); free = B.steps_of(T.folder(self.o, p, g, None, "free", 0)); u = q[j]["u"]
                    self.assertEqual(e[p["step"]]["call"]["arguments"]["approach"], a); self.assertEqual(e[u]["call"], q[j]["step"]["call"]); self.assertEqual([x["call"]["name"] for x in e], ["locate", "grasp", "locate", "place", "done"])
                    self.assertEqual([x["obs_text"] for x in e[:u + 1]], [x["obs_text"] for x in free[:u + 1]]); self.assertEqual([x.get("replayed", False) for x in e], [True] * 4 + [False])
            one, two, F, C = T.select(self.o, p); self.assertIsNone(one[1]); self.assertEqual(C[two[0]][two[1]], max(max(c) for c in C))
        R = {r["point"]: r for r in B.J(self.o + "/result.json")}
        for p in B.J(self.o + "/points.json"):
            if not T.two(p): self.assertEqual((R[p["id"]]["two_one"], R[p["id"]]["two_recorded"]), (0, 0)); self.assertFalse(os.path.exists(f"{self.o}/ep/{p['id']}"))

    def test_place_request_is_what_the_4B_would_get(self):
        quiet(T.pick, self.head90(), self.o); quiet(T.run, self.o, "free"); p = self.points()[0]; st, u = T.path(self.o, p, 1); fakes2.SEEN.clear()
        B.simulate(dict(task=p["task"], seed=p["seed"], world=p["world"], rec=st, step=u, candidate=None, out=self.d + "/x")); r = B.J(self.d + "/x/result.json"); self.assertTrue(r["replay_ok"])
        self.assertEqual([s["call"]["name"] for s in r["samples"]], ["place"] * 8); txt = fakes2.SEEN[0][-1]["content"][-1]["text"]; self.assertEqual(txt, st[u]["obs_text"])

    def test_a_fixed_place_costs_its_thinking_time(self):
        """the clock after a repeated place = clock at the place + time the 4B took for that very sample; nothing else waits"""
        quiet(T.pick, self.head90(3), self.o); os.environ["FAKE_THINK"] = "1.5"; [quiet(T.run, self.o, s) for s in STAGES[:3]]; n = 0
        for p in self.points():
            for g in (0, 1):
                th = B.J(f"{self.o}/ep/{p['id']}/place_g{g}/think.json"); self.assertEqual(len(th), 8); self.assertTrue(all(1.5 <= x < 2.5 for x in th))
                for j in (0, 1):
                    f = T.folder(self.o, p, g, j, "combo", 0); s = B.steps_of(f); u = T.places(self.o, p, g)[j]["u"]; self.assertIn(B.J(f + "/job.json")["think"], th); clock = lambda x: int(B.TIME.search(x["obs_text"])[1]); n += 1
                    self.assertGreaterEqual(s[u]["t_end"], clock(s[u]) + 1.4); self.assertLess(s[u]["t_end"], clock(s[u]) + 3); self.assertLess(s[p["step"]]["t_end"], clock(s[p["step"]]) + 1)
                    e = B.steps_of(T.folder(self.o, p, g, None, "free", 0)); self.assertEqual(s[u]["obs_text"], e[u]["obs_text"])      # the 4B sees the same clock as before
        self.assertGreater(n, 0)

    def test_two_parts_make_the_same_queue(self):
        quiet(T.pick, self.head90(), self.o); P = self.points()
        for s in STAGES:
            for i in (0, 1): B.PART = [i, 2]; quiet(T.run, self.o, s)
        self.assertNotIn("NOT FINAL", quiet(T.head, self.o)); self.assertTrue(all(T.select(self.o, p) for p in P))

    def test_one_place_only(self):
        """after a top grasp there is one place: no choice, its free runs count; with no choice after both grasps the arms are the same runs"""
        _, t = self.all(10, FAKE_STOP="1"); self.assertNotIn("NOT FINAL", t); P = self.points(); print("\n" + t)
        for p in P:
            for g in (0, 1):
                right = p["grasps"][g]["call"]["arguments"]["approach"] == "right"; self.assertEqual(len(T.places(self.o, p, g)), 0 if right else 2)
            self.assertIn("place choice after 1 of 2", t)

    def test_grasp_that_comes_out_differently(self):
        log, t = self.all(10, FAKE_SLIP="1"); print("\n" + t); self.assertNotIn("NOT FINAL", t); self.assertGreater(int(re.search(r"chosen anew: (\d+)", t)[1]), 0); n = 0
        for p in self.points():
            for d in os.listdir(f"{self.o}/ep/{p['id']}"):
                if d.endswith("_again"): n += 1; self.assertFalse(B.J(f"{self.o}/ep/{p['id']}/{d[:-6]}/result.json")["replay_ok"]); self.assertFalse(any(x["call"]["name"] == "place" for x in B.steps_of(f"{self.o}/ep/{p['id']}/{d[:-6]}")))
        self.assertGreater(n, 0)

    def test_cap_errors_and_missing_runs(self):
        quiet(T.pick, self.head90(), self.o); quiet(T.run, self.o, "free"); p = self.points()[0]; f = T.folder(self.o, p, 0, None, "free", 1); r = B.J(f + "/result.json"); B.write(f + "/result.json", dict(r, infra_error="x"))
        self.assertIsNone(T.select(self.o, p)); self.assertIn("NOT FINAL", quiet(T.head, self.o)); quiet(T.run, self.o, "free"); self.assertIsNone(B.J(f + "/result.json")["infra_error"])      # run again
        for s in STAGES[1:3]: quiet(T.run, self.o, s)
        n = len(open(self.o + "/started.txt").readlines()); B.CAP = n + 2; self.assertIn("CAP", quiet(T.run, self.o, "fresh")); self.assertEqual(len(open(self.o + "/started.txt").readlines()), n + 2); self.assertIn("NOT FINAL", quiet(T.head, self.o))


class Selection(unittest.TestCase):
    def sim(self, q, n=40000):
        """true success of the chosen arms and their fresh estimate; q[g][j], the 4B takes each place half the time"""
        r = random.Random(0); f = lambda p, k: sum(r.random() < p for _ in range(k)) / k; e = t = 0
        for i in range(n):
            s = r.random() < 0.5; Q = q[::-1] if s else q; F = [sum(c) / 2 for c in Q]; (a, _), (g, j) = T.choose([f(x, 4) for x in F], [[f(x, 2) for x in c] for c in Q], i); e += f(Q[g][j], 3) - f(F[a], 3); t += Q[g][j] - F[a]
        return 100 * e / n, 100 * t / n
    def test_no_effect_gives_zero(self):
        for q in ([[.5, .5], [.5, .5]], [[.3, .3], [.7, .7]]): e, t = self.sim(q); self.assertLess(abs(e), 0.8); self.assertLess(abs(t), 0.4, q)
    def test_grasp_that_needs_its_place(self): e, t = self.sim([[.5, .5], [.9, .1]]); self.assertGreater(t, 10); self.assertLess(abs(e - t), 1)
    def test_no_place_choice_is_the_same_arm(self):
        for i in range(500):
            r = random.Random(i); F = [r.choice((0, .25, .5, .75, 1)) for _ in "ab"]; self.assertEqual(*T.choose(F, [None, None], i))
    def test_rule(self):
        for x, v in (((5, .1, 9), "TRY IN TRAINING"), ((12, 0, 24), "NO CONCLUSION"), ((4.9, 1, 9), "NO CONCLUSION"), ((2, -1, 4.9), "DROP"), ((2, 1, 4.9), "DROP"), ((2, -1, 5), "NO CONCLUSION"), ((-6, -9, -3), "DROP")): self.assertEqual(T.verdict(*x), v, x)
    def test_equal_budgets(self): self.assertEqual(2 * T.FREE, 4 * T.COMBO)


if __name__ == "__main__": unittest.main()
