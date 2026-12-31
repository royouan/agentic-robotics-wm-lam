"""No RoboTwin, no GPU:  $PY test_confirm.py   (TA_REPO = the harness repo with the stage 2 files)"""
import contextlib, io, json, os, sys, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TA_REPO", Path(os.environ.get("TA_ROOT", ".")) / "bench/repo"))
sys.path[:0] = [str(HERE), str(REPO / "tests")]
import test_fork as TF  # noqa: E402
import confirm as C  # noqa: E402
import run_confirm as R  # noqa: E402
import analyze_confirm as A  # noqa: E402

real = TF.policy


def policy(kind, body):
    """careful, careless: as in stage 2, and both say done again when asked. fixer: careless first, repairs when asked. breaker: undoes a solved task."""
    last = body["messages"][-1]["content"][-1]["text"]
    if "ON HOLD" in last:
        if kind in ("fixer", "breaker"): return "grasp", {"arm": "right", **TF.CUP}
        return "done", {"checks": [TF.ON] if kind == "careful" else []}
    if kind == "breaker" and last.startswith("Result of grasp") and any("ON HOLD" in json.dumps(m["content"]) for m in body["messages"]):
        return "give_up", {}
    return real({"fixer": "careless", "breaker": "careful"}.get(kind, kind), body)


class Episode(unittest.TestCase):
    def setUp(self): TF.policy = policy
    def tearDown(self): TF.policy = real

    def go(self, kind):
        sim, srv = TF.Sim(), TF.Server(kind); H = TF.H_(sim, list(sim.names))
        return (*C.episode(sim, H, *TF.ARGS, srv.url, "qwen"), srv.bodies)

    def test_right_done_stays_right(self):
        r, steps, B = self.go("careful")
        self.assertTrue(r["asked"] and r["base"] and r["confirm"] and not r["moved"])
        self.assertEqual(r["confirm_calls"], r["base_calls"] + 1)
        self.assertEqual([s["part"] for s in steps].count("confirm"), 1)

    def test_wrong_done(self):
        r, _, B = self.go("careless")
        self.assertTrue(r["asked"] and not r["base"] and not r["confirm"])
        self.assertEqual(r["left"], [json.dumps(TF.ON)])
        self.assertIn(json.dumps(TF.ON), json.dumps(json.loads(json.dumps(B[-1]["messages"][-1]["content"][-1]["text"]))).replace('\\"', '"'))

    def test_repair_and_damage(self):
        r = self.go("fixer")[0]; self.assertEqual((r["base"], r["confirm"], r["moved"]), (False, True, True))
        r = self.go("breaker")[0]; self.assertEqual((r["base"], r["confirm"], r["confirm_end"]), (True, False, "give_up"))

    def test_asks_only_once_and_same_start(self):
        r, _, B = self.go("careful")
        self.assertEqual(sum("ON HOLD" in json.dumps(b["messages"][-1]) for b in B), 1)
        sim, srv = TF.Sim(), TF.Server("careful"); C.FP.play(sim, TF.H_(sim, list(sim.names)), *TF.ARGS, srv.url, "qwen")      # the unchanged harness
        self.assertEqual([b["messages"] for b in B[:r["base_calls"]]], [b["messages"] for b in srv.bodies])

    def test_no_done_and_no_room(self):
        r = self.go("stuck")[0]; self.assertFalse(r["asked"] or r["base"] or r["confirm"])
        n, C.FP.PL.CAP = C.FP.PL.CAP, self.go("careful")[0]["base_calls"] + C.MIN_LEFT - 1
        try: r = self.go("careful")[0]; self.assertTrue(r["base"] and r["confirm"] and not r["asked"])
        finally: C.FP.PL.CAP = n

    def test_message(self):
        self.assertNotIn("left out", C.message([], []))
        for m in (C.message([], []), C.message(["x"], ["y"])): self.assertFalse("REJECTED" in m or "fail" in m)


class Plan(unittest.TestCase):
    def test_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            for t in ("a", "b", "c"): Path(d, f"{t}__demo_randomized__seed0.json").write_text(json.dumps({"seeds": list(range(12))}))
            J = R.jobs(d, range(12), ["base4b", "ta4b"], 3)
        self.assertEqual(len(set(J)), len(J)); self.assertEqual({j[:2] + j[3:] for j in J if j[2] == "ta4b"}, {j[:2] + j[3:] for j in J if j[2] == "base4b"})
        self.assertEqual(sum(j[3] == 0 for j in J), 72); self.assertTrue(0 < sum(j[3] for j in J) < 60); self.assertEqual([j[3] for j in J], sorted(j[3] for j in J))

    def test_table(self):
        X = [dict(planner=p, scene=f"{t}-{i}", task=t, rep=0, base=i % 2 == 0, confirm=(i % 2 == 0) or (p == "ta4b" and i % 4 == 1), asked=True, moved=False, base_calls=5, confirm_calls=6,
                  confirm_end="model_done", left=["c"] if i % 4 == 1 else [], null=[]) for p in ("base4b", "ta4b") for t in "abcde" for i in range(20)]
        f = io.StringIO()
        with contextlib.redirect_stdout(f): A.report(X + [{**X[0], "rep": 1, "confirm": False}], "base4b", "ta4b")
        s = f.getvalue(); self.assertIn("+25.0", s); self.assertIn("saved 25 broken 0", s); self.assertIn("same 100 scenes:  +25.0", s); self.assertIn("confirm result changed 1", s)
        self.assertIn("dynamic - best fixed (always ask)   +0.0", s)
        Y = [{**x, "confirm": x["confirm"] and i % 4 != 0} for i, x in enumerate(X)]                    # asking everyone also breaks solved tasks: only the dynamic rule wins
        f = io.StringIO()
        with contextlib.redirect_stdout(f): A.report(Y, "base4b", "ta4b")
        self.assertIn("dynamic - best fixed (never ask)  +25.0", f.getvalue())


if __name__ == "__main__":
    unittest.main()
