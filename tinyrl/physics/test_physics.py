"""labels.py on a fake scene (python 3.11, numpy scipy pillow transforms3d) and probe.py on made-up data.   set REPO_DIR and TEST_DATA (recorded runs, not included); PYTHONPATH=tinyrl/branch"""
import collections, io, json, os, shutil, tempfile, unittest, unittest.mock, warnings
from contextlib import redirect_stdout
os.environ.update(ROLL_T="1.0", BRANCH_URL="http://fake", PAR="8")
import numpy as np, labels as T, fakes3, probe as P
B = T.B


def quiet(f, *a):
    o = io.StringIO()
    with redirect_stdout(o): f(*a)
    return o.getvalue()


class Labels(unittest.TestCase):
    def setUp(self): warnings.simplefilter("ignore"); os.environ.pop("FAKE_DRIFT", None); self.d = tempfile.mkdtemp(); self.P = fakes3.install(); self.f, B.__file__ = B.__file__, fakes3.__file__
    def tearDown(self): B.__file__ = self.f; shutil.rmtree(self.d); os.environ.pop("FAKE_DRIFT", None)
    def record(self, n=4):
        ok = [t for t in range(1000, 1090) if t not in B.dev_tasks()][:n]; dev = min(B.dev_tasks())
        for t in ok + [dev]:
            for i in range(4): fakes3.fakes.episode(self.P, f"{self.d}/l90/r{i}/t{t}_s{10 + t % 30}", t, 10 + t % 30); fakes3.fakes.episode(self.P, f"{self.d}/g90/roll/1/e{i}/t{t}_s12", t, 12)
        h = self.d + "/head"; quiet(B.pick_head, self.d + "/l90", h); [quiet(B.run, h, s) for s in ("probe", "A", "B")]; return h
    def all(self, h): o = self.d + "/o"; a = quiet(T.pick, o, h, self.d + "/g90", self.d + "/l90"); quiet(T.run, o, h); return o, a, quiet(T.make, o, h)

    def test_labels_are_the_truth(self):
        h = self.record(); o, a, m = self.all(h); print("\n" + a + m); R = [json.loads(l) for l in open(o + "/labels.jsonl")]; self.assertFalse({int(r["task"]) for r in R} & B.dev_tasks()); self.assertIn("dropped {}", m); self.assertNotIn("WARNING", m); seen = collections.Counter()
        for r in R:
            c, l, x = r["call"]["name"], r["labels"], r["call"]["arguments"]; e = B.steps_of(json_dir(o, r)); g = [s["call"]["arguments"]["approach"] for s in e[:r["k"]] if s["call"]["name"] == "grasp"]; g = g[0] if g else None
            if c == "grasp": top = x["approach"] == "top"; self.assertEqual((l["held"], l["helps"], l["kept"], l["relation"]), (int(top), int(top), None, None)); self.assertEqual(bool(r["ok_but"]), not top)
            if c == "lift": self.assertEqual((l["kept"], l["held"]), (None if g == "left" else 1, None))
            if c == "place": self.assertEqual((l["relation"], l["stays"], l["new_goal"]), {"left": (0, None, 0)}.get(g, (1, int(x["ref"] == "drawer" or g == "right"), int(g == "top" and x["ref"] == "drawer"))))
            seen[c, bool(r["ok_but"])] += 1
        self.assertTrue(seen["grasp", True] and seen["place", True]); self.assertRegex(m, r"0\.5 cm\): (\d+)/\1,"); self.assertRegex(m, r"recording (\d+)/\1\n")
        H = [r for r in R if "point" in r]; self.assertEqual(len(H), sum(len(p["cands"]) for p in B.ready(h))); self.assertTrue(all(len(r["A"]) >= 2 for r in H)); n = len(open(o + "/started.txt").readlines()); quiet(T.run, o, h); self.assertEqual(n, len(open(o + "/started.txt").readlines()))
        S = collections.defaultdict(set); [S[r["state"]].add((r["k"], r["task"], r["seed"])) for r in R]; self.assertTrue(all(len(v) == 1 for v in S.values()))

    def test_a_repetition_that_differs_is_dropped(self):
        h = self.record(3); os.environ["FAKE_DRIFT"] = "1"; o, a, m = self.all(h); self.assertRegex(m, "gripper elsewhere"); self.assertIn("WARNING", m)
        for r in map(json.loads, open(o + "/labels.jsonl")):      # what is left agrees up to and including the call
            if "point" not in r: d = r["id"].split("_k")[0]; F = B.J(f"{o}/ep/{d}/facts.json"); self.assertGreater(T.agree(B.steps_of(json_dir(o, r)), F)[0], r["k"])

    def test_refused(self):
        for t, s in ((min(B.dev_tasks()), 12), (5, 12), (1001 if 1001 not in B.dev_tasks() else 1002, 5), (1001 if 1001 not in B.dev_tasks() else 1002, 41)):
            with self.assertRaises(ValueError): T.allowed(t, s)

    def test_relation(self):
        b, d = [[.5, .1, 0], [.7, .3, .1]], dict(left=[0, -1], right=[0, 1], front=[1, 0], back=[-1, 0]); f = lambda p, **a: T.relation(dict(ref="x", **a), p, b, d)
        self.assertTrue(f([.6, .2, .05], relation="in") and f([.6, .2, .11], relation="on") and f([.6, .02, 0], relation="left_of") and f([.6, .38, 0], relation="right of") and f([.6, .38, 0], relation="near")); self.assertFalse(f([.8, .2, 0], relation="in") or f([.6, .2, .02], relation="on") or f([.6, .38, 0], relation="left_of") or f([.6, .6, 0], relation="near") or T.relation(dict(ref="table", xy=[.5, .5]), [.6, .5, 0], None, d)); self.assertTrue(T.relation(dict(ref="table", xy=[.5, .5]), [.51, .5, 0], None, d))


def json_dir(o, r): return next(p["dir"] for p in B.J(o + "/jobs.json") if r["id"].startswith(p["id"] + "_k"))


class Probe(unittest.TestCase):
    """a made-up world: scene = how easy the state is, call = how good the call is there"""
    def world(self, know_call, d, tasks=40, seed=0):
        g = np.random.default_rng(seed); R, B1, B2 = [], [], []; W = g.normal(size=(3, 60))
        def add(**r): R.append(dict(r, id=f"c{len(R)}")); B1.append(np.stack([z1] * 2)); B2.append(np.stack([z2, g.normal(size=60)]))
        for t in range(tasks):
            for s in range(10):
                scene = g.normal() * 1.5; z1 = scene * W[0] + .3 * g.normal(size=60); head = s >= 7; n = 3 if head else 5
                Q = g.normal(size=n) * 1.5; A = [[int(g.random() < P.sig(scene + q)) for _ in range(2)] for q in Q]; win = max(range(n), key=lambda c: (sum(A[c]), g.random()))      # as in head90: B runs only for the winner of A and the recorded call
                for c in range(n):
                    q = Q[c]; z2 = z1 + W[1] + (q * W[2] if know_call else 0) + .3 * g.normal(size=60); p = P.sig(scene + q); y = int(g.random() < p); L = dict.fromkeys(P.NAMES); L.update(helps=y, held=y)
                    add(task=str(1000 + t), state=f"{t}_{s}", labels=L, call=dict(name="grasp", arguments=dict(object="cup", yaw=round(float(g.normal()), 2))), **(dict(point=f"p{t}_{s}", cand=c, A=A[c], B=[int(g.random() < p) for _ in range(3)] if c in (0, win) else []) if head else {}))
        open(d + "/l.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R)); np.savez(d + "/f.npz", id=np.array([r["id"] for r in R]), B1=np.array(B1), B2=np.array(B2), B2t=np.array(B2)); o = io.StringIO()
        with redirect_stdout(o): r = P.run(d + "/l.jsonl", d + "/f.npz", d + "/o.json")
        return r, o.getvalue()
    def test_both_worlds(self):
        """a hidden state that knows the call: always CONTINUE. one that knows only the scene: high AUROC, order at 50% on average (null.txt: 100 worlds)"""
        d = tempfile.mkdtemp(); r, t = self.world(True, d); print("\n" + t); self.assertEqual(r["decision"], "CONTINUE"); self.assertEqual(r["B1 linear"]["order_success"], [.5] * 3); self.assertGreater(r["B2 linear"]["order_physical"][1], .5)
        with unittest.mock.patch.object(P, "SETS", ("B0", "B1", "B2")): N = [self.world(False, d, seed=s)[0] for s in range(6)]
        shutil.rmtree(d); [self.assertGreater(r["B2 linear"]["auroc"]["helps"][0], .65) for r in N]; self.assertLess(abs(np.mean([r["B2 linear"]["order_success"][0] for r in N]) - .5), .04); self.assertGreaterEqual(sum(r["decision"].startswith("SCENE ONLY") for r in N), 3)
    def test_folds_hold_whole_tasks_out(self):
        """labels that are a private secret of each task cannot be predicted: any leak between folds would show"""
        g = np.random.default_rng(1); T_ = np.repeat(np.arange(40), 30).astype(str); X = np.eye(40)[T_.astype(int)] + .01 * g.normal(size=(1200, 40)); Y = np.repeat(g.integers(0, 2, 40), 30)[:, None].astype(float); out, _, _ = P.crossfit([X], Y, T_, X[:0], T_[:0]); [self.assertLess(P.auroc(z[:, 0], Y[:, 0]), .7) for z, _ in out.values()]
    def test_measures(self):
        z, y = np.array([.1, .4, .35, .8]), np.array([0, 0, 1, 1]); self.assertEqual(P.auroc(z, y), .75); self.assertEqual(P.auroc(np.ones(4), y), .5); self.assertEqual(P.order(dict(a=[0, 1, 2], b=[3]), z, y), [("a", .5)])
        H = [dict(cand=0, A=[0, 0], B=[0, 0, 1]), dict(cand=1, A=[1, 1], B=[1, 1, 1]), dict(cand=2, A=[1, 0], B=[])]; self.assertAlmostEqual(P.gain(dict(p=[0, 1, 2]), H, [0, 1, 0], "B")[0][1], 2 / 3); self.assertIsNone(P.gain(dict(p=[0, 1, 2]), H, [0, 0, 1], "B")[0][1]); self.assertEqual(P.gain(dict(p=[0, 1, 2]), H, [0, 0, 1], "A")[0][1], .5); self.assertEqual(P.gain(dict(p=[0, 1, 2]), H, [1, 0, 0], "B")[0][1], 0)
    def test_rule(self):
        o, m = [.5] * 3, [.55, .4, .7]; self.assertEqual(P.verdict([.65, .51, .8], m, o, .9), "CONTINUE"); self.assertNotEqual(P.verdict([.65, .51, .8], [.66, .5, .8], o, .9), "CONTINUE"); self.assertTrue(P.verdict([.5, .42, .58], m, o, .8).startswith("SCENE")); self.assertEqual(P.verdict([.55, .45, .66], m, o, .8), "NO CONCLUSION"); self.assertEqual(P.verdict([.5, .42, .58], m, o, .55), "NO CONCLUSION")


if __name__ == "__main__": unittest.main(verbosity=2)
