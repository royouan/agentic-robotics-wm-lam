"""python -m unittest test_branch   (Python 3.11 with numpy scipy pillow transforms3d; REPO_DIR = repo_fast; SIGNAL = recorded attempts)"""
import io, json, os, random, shutil, tempfile, unittest, warnings
from contextlib import redirect_stdout
R = os.environ["RESULTS"]      # folder with repo_fast/ and recorded attempts
os.environ.setdefault("REPO_DIR", R + "/repo_fast"); os.environ.update(ROLL_T="1.0", BRANCH_URL="http://fake", PAR="6")
SIGNAL = os.environ.get("SIGNAL", R + "/runs/pilot1n_sig")
import branch as B, fakes, numpy as np


def quiet(f, *a):
    o = io.StringIO()
    with redirect_stdout(o): r = f(*a)
    return r, o.getvalue()


class Base(unittest.TestCase):
    def setUp(self): warnings.simplefilter("ignore", ResourceWarning); self.d = tempfile.mkdtemp(); self.P = fakes.install(); B.CAP = 600; os.environ.pop("FAKE_DRIFT", None)
    def tearDown(self): shutil.rmtree(self.d)
    def signal(self, tasks=((50, 10), (0, 11), (1, 12)), n=6):
        for t, s in tasks:
            while True:
                for i in range(n): shutil.rmtree(f"{self.d}/sig/r{i}/t{t}_s{s}", True); fakes.episode(self.P, f"{self.d}/sig/r{i}/t{t}_s{s}", t, s)
                if 0 < sum(B.strict(B.J(f"{self.d}/sig/r{i}/t{t}_s{s}/result.json")) for i in range(n)) < n: break
        return self.d + "/sig"


class Rules(Base):
    def test_only_states_10_to_39(self):
        for s in list(range(10)) + list(range(40, 50)):
            with self.assertRaises(ValueError): B.simulate(dict(seed=s, task=0))
            os.makedirs(f"{self.d}/x{s}/r0/t3_s{s}"); B.write(f"{self.d}/x{s}/r0/t3_s{s}/result.json", {})
            with self.assertRaises(ValueError): B.pick(f"{self.d}/x{s}", self.d + "/o")
        self.assertEqual([B.check_state(s) for s in (10, 39)], [10, 39])

    def test_same_call(self):
        c = lambda **a: B.canon(dict(name="place", arguments=a))
        self.assertEqual(c(object="Cup ", xy=[0.412, 0.1]), c(xy=[0.41, 0.1], object="cup")); self.assertNotEqual(c(xy=[0.41, 0.1]), c(xy=[0.45, 0.1]))

    def test_cap(self):
        B.CAP = 3; self.assertEqual([B.start(self.d) for _ in range(5)], [True] * 3 + [False] * 2)

    def test_selection_by_luck_gives_no_go(self):
        """equal calls: choosing best and worst on stage A must not produce an effect in stage B"""
        g = random.Random(1); go = 0; M = []
        for _ in range(200):
            X = []
            for i in range(24):
                p = g.random(); f = lambda k: sum(g.random() < p for _ in range(k)) / k; [f(4) for _ in range(3)]; X.append((i, f(4) - f(4)))
            m, _, _, y = B.decide(X); go += y; M.append(m)
        self.assertLess(abs(sum(M) / 200), 0.02); self.assertLess(go / 200, 0.05)


class Real(unittest.TestCase):
    def test_pick_on_the_recorded_attempts(self):
        d = tempfile.mkdtemp(); _, t = quiet(B.pick, SIGNAL, d); P = B.J(d + "/points.json"); shutil.rmtree(d); print("\nreal data:", t.strip())
        self.assertEqual(len({p["id"] for p in P}), len(P)); self.assertTrue(all(10 <= p["seed"] <= 39 and p["base"] in p["siblings"] for p in P))
        self.assertTrue(all(B.steps_of(p["base"])[p["step"]]["k"] == p["step"] for p in P))


class Restore(Base):
    def job(self, base, step, cand=None, world=1, name="p"): return dict(task=0, seed=10, world=world, rec=B.steps_of(base), step=step, candidate=cand, out=f"{self.d}/{name}")

    def test_request_is_the_one_the_harness_sends(self):
        """same world, up to the call before the random grasp: system text, history, clock, images, everything"""
        fakes.SEEN.clear(); base = self.d + "/base"; fakes.episode(self.P, base, 0, 10, world=1); sent = list(fakes.SEEN)
        for t in (0, 1):
            fakes.SEEN.clear(); B.simulate(self.job(base, t, name=f"p{t}")); res = B.J(f"{self.d}/p{t}/result.json")
            self.assertTrue(res["replay_ok"]); self.assertEqual(len(res["samples"]), B.SAMPLES); self.assertEqual(fakes.SEEN[0], sent[t])

    def test_same_world_comes_back_and_other_world_does_not(self):
        base = self.d + "/base"; fakes.episode(self.P, base, 0, 10); at = []
        for i, w in enumerate((1, 1, 2)): np.random.seed(i); B.simulate(self.job(base, 1, world=w, name=f"w{i}")); at.append(B.J(f"{self.d}/w{i}/result.json")["at"])
        self.assertEqual(at[0], at[1]); self.assertGreater(B.dist_cm(at[0]["poses"], at[2]["poses"]), 0.1); self.assertNotEqual(at[0]["text"], at[2]["text"])

    def test_candidate_replaces_the_call_and_the_clock_is_the_recorded_one(self):
        base = self.d + "/base"; fakes.episode(self.P, base, 0, 10); f = base + "/episode.json"; e = B.J(f)
        e["steps"][1]["obs_text"] = B.TIME.sub("Time used: 200/", e["steps"][1]["obs_text"]); B.write(f, e)
        c = dict(raw="</think><tool_call>x</tool_call>", reasoning=None, think="", finish_reason="stop", call=dict(name="grasp", arguments=dict(object="cup", approach="left")))
        B.simulate(self.job(base, 1, c)); s = B.steps_of(self.d + "/p"); r = B.J(self.d + "/p/result.json")
        self.assertEqual(s[1]["call"], c["call"]); self.assertEqual([x.get("replayed", False) for x in s], [True, True, False, False])
        self.assertIn("Time used: 200/450", s[1]["obs_text"]); self.assertIn("Time used: 200/450", s[2]["obs_text"]); self.assertGreaterEqual(r["seconds"], 200); self.assertTrue(r["replay_ok"])

    def test_wrong_replay_is_reported(self):
        base = self.d + "/base"; fakes.episode(self.P, base, 0, 10); f = base + "/episode.json"; e = B.J(f); e["steps"][0]["result"] = {"code": "NOT_SEEN"}; B.write(f, e)
        B.simulate(self.job(base, 1)); r = B.J(self.d + "/p/result.json"); self.assertFalse(r["replay_ok"]); self.assertNotIn("samples", r)


class Queue(Base):
    def setUp(self): super().setUp(); self.f = B.__file__; B.__file__ = fakes.__file__; self.o = self.d + "/out"
    def tearDown(self): B.__file__ = self.f; super().tearDown()


class Pipeline(Queue):
    def test_all_stages(self):
        B.pick(self.signal(), self.o)
        for s in ("probe", "A", "B"): self.assertTrue(B.run(self.o, s))
        n = len(open(self.o + "/started.txt").readlines()); B.run(self.o, "A"); self.assertEqual(n, len(open(self.o + "/started.txt").readlines()))      # nothing is repeated
        B.table(self.o); B.export(self.o); L = [json.loads(l) for l in open(self.o + "/calls.jsonl")]; G = [r for r in L if r["call"]["name"] == "grasp"]
        rate = lambda a: [sum(r[k] for r in G if r["call"]["arguments"]["approach"] == a) for k in ("successes", "tries")]
        l, r = rate("left"), rate("right"); print("left", l, "right", r); self.assertGreater(l[0] / l[1], r[0] / r[1])
        self.assertTrue(all(x["fidelity"]["invalid"] == 0 and x["fidelity"]["same_prompt"] == x["tries"] for x in L))
        W = [json.loads(l) for l in open(self.o + "/weights.jsonl")]; self.assertTrue(W)
        for p in {w["point"] for w in W}: self.assertAlmostEqual(sum(w["weight"] * w["advantage"] for w in W if w["point"] == p), 0, 6)
        for p in map(json.loads, open(self.o + "/pairs.jsonl")): self.assertNotEqual(p["chosen"], None); self.assertGreaterEqual(p["confidence"], 0.9)


class Drift(Queue):
    def test_unfaithful_simulator_is_not_counted(self):
        B.pick(self.signal(((50, 10),)), self.o); B.KA, k = 2, B.KA; B.run(self.o, "probe"); os.environ["FAKE_DRIFT"] = "1"
        try: B.run(self.o, "A"); L = list(B.rows(self.o))
        finally: B.KA = k
        self.assertTrue(L); self.assertTrue(all(r["tries"] == 0 and r["fidelity"]["invalid"] == 2 for r in L))


class Fidelity(Queue):
    def test_gate(self):
        """deterministic calls only (locate, done): passes; with a drifting simulator it must fail"""
        E = []
        for t in (50, 0):
            d = f"{self.d}/sig/r0/t{t}_s10"; fakes.episode(self.P, d, t, 10, world=1); e = B.J(d + "/episode.json"); e["steps"] = [e["steps"][0], dict(e["steps"][3], k=1, image="001.jpg", obs_text=e["steps"][1]["obs_text"])]
            B.write(d + "/episode.json", e); B.write(d + "/result.json", dict(success=False, end_reason="model_done")); E.append(dict(id=f"t{t}_s10", dir=d, object_suite=t == 50))
        B.write(self.o + "/fid.json", E); self.assertTrue(B.run(self.o, "fid")); shutil.rmtree(self.o + "/ep"); os.environ["FAKE_DRIFT"] = "1"; self.assertFalse(B.run(self.o, "fid"))


if __name__ == "__main__": unittest.main()
