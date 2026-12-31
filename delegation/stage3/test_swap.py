"""Checks that need neither RoboTwin assets nor a GPU:  $PY test_swap.py   (TA_REPO = the harness repo with the stage 2 files)
Uses the small world and the scripted planners of stage 2's tests/test_fork.py. Not covered: RoboTwin scenes, rendering, SAM3, motion planning."""
import collections, contextlib, io, json, os, sys, types, unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TA_REPO", Path(os.environ.get("TA_ROOT", ".")) / "bench/repo"))
sys.path[:0] = [str(HERE), str(REPO / "tests")]
import test_fork as TF  # noqa: E402  (also installs the stand-ins for RoboTwin modules)
import report_swap as RS  # noqa: E402
import analyze_swap as AN  # noqa: E402

CALL = {"name": "place", "arguments": {"arm": "right", "object": "cup", "ref": "plate"}}
RES = {"right": {"code": "OFF_TARGET", "target": "top surface", "target_cm": [20.0, 0.0, 1.0], "xy_corrections_cm": [], "turned_deg": 10, "regrasped": True,
                 "object_now": {"center": [12, 0, 3], "bottom_z": 1}, "placed_offset_cm": [-8, 0], "off_target": {"dx_cm": -8, "dy_cm": 0}, "why": "secret"}}


class H2(TF.H_):
    """the small world, with the target in the place result like the real harness"""
    def call(self, name, a):
        r = super().call(name, a)
        if name == "place":
            r[a["arm"]].update(target="top surface", target_cm=[20.0, 0.0, 1.0], xy_corrections_cm=[])
        return r


class Report(unittest.TestCase):
    def test_only_the_verdict_differs(self):
        R = {k: RS.make_report(k, CALL, RES, "s")["right"] for k in RS.REPORTS}
        for k in RS.REPORTS[:4]:
            self.assertEqual({q: R[k][q] for q in RS.KEEP}, {q: RES["right"][q] for q in RS.KEEP})
            self.assertFalse({"regrasped"} & set(R[k]) or "secret" in json.dumps(R[k]))
        self.assertEqual([R[k]["code"] for k in RS.REPORTS[:4]], ["OK", "OFF_TARGET", "RELEASED_NOT_SEEN", "OFF_TARGET"])
        self.assertAlmostEqual(np.hypot(*R["off"]["placed_offset_cm"]), RS.OFF_CM, delta=.1)
        self.assertLess(np.hypot(*R["ok"]["placed_offset_cm"]), 1)
        self.assertEqual({k: v for k, v in R["off"].items() if k != "why"}, {k: v for k, v in R["off_nohint"].items() if k != "why"})
        self.assertNotIn("re-grasp", R["off_nohint"]["why"])
        self.assertIs(RS.make_report("original", CALL, RES, "s"), RES)
        self.assertEqual(RS.make_report("off", CALL, RES, "s"), RS.make_report("off", CALL, RES, "s"))

    def test_wording_is_the_harness_wording(self):
        src = (REPO / "harness/bimanual/planner.py").read_text()
        self.assertIn(RS.make_report("off", CALL, RES, "s")["right"]["why"], src)
        self.assertIn(RS.make_report("unseen", CALL, RES, "s")["right"]["why"].replace("cup", "{obj}"), src)

    def test_which_places_count(self):
        ok = lambda c, r: RS.place_result(c, r) is not None
        self.assertTrue(ok(CALL, RES))
        self.assertFalse(ok(CALL, {"right": {"code": "UNREACHABLE", "target_cm": [1, 2, 3]}}))
        self.assertFalse(ok(CALL, {"code": "ERROR"}) or ok({"name": "place", "arguments": [1]}, RES) or ok({"name": "carry", "arguments": CALL["arguments"]}, RES))

    def test_reaction(self):
        S = lambda *c: [{"call": {"name": n, "arguments": a}} for n, a in c]
        g, look = ("grasp", {"object": "Cup "}), ("locate", {"objects": ["cup"]})
        self.assertTrue(RS.reaction(S(look, g), "cup")["redo"])
        self.assertFalse(RS.reaction(S(("done", {}), g), "cup")["redo"])
        self.assertFalse(RS.reaction(S(look, look, look, look, g), "cup")["redo"])
        self.assertFalse(RS.reaction(S(("grasp", {"object": "plate"})), "cup")["redo"])
        self.assertTrue(RS.reaction(S(("bimanual", {"calls": [{"name": "grasp", "arguments": {"object": "cup"}}]})), "cup")["redo"])
        self.assertEqual(RS.reaction([{"k": 3, "error": "x"}], "cup"), {"redo": False, "first": None})


class Swap(unittest.TestCase):
    def setUp(self):
        self.real, TF.FS.SimSnapshot = TF.FS.SimSnapshot, TF.NoSim

    def tearDown(self):
        TF.FS.SimSnapshot = self.real

    def go(self, kind="careful"):
        sim, srv = TF.Sim(), TF.Server(kind)
        H = H2(sim, list(sim.names))
        fz = RS.Freeze(H)
        RS.FP.play(sim, H, *TF.ARGS, srv.url, "qwen", on_result=fz)
        n0 = len(srv.bodies)
        rows, new = [], {}
        for k in fz.found:                                              # one kind at a time, so its requests can be told apart
            n = len(srv.bodies)
            rows += RS.swap_all(sim, H, *TF.ARGS, {k: fz.found[k]}, {kind: (srv.url, "qwen")}, RS.REPORTS, "k")
            new[k] = srv.bodies[n:]
        return fz, rows, srv.bodies[:n0], new

    def test_same_state_only_the_report_differs(self):
        fz, rows, src, new = self.go()
        self.assertEqual({k: v["code"] for k, v in fz.seen.items()}, {"missed": "OFF_TARGET", "solved": "OK"})
        self.assertTrue(all(r["valid"] for r in rows))
        for kind, (fork, _) in fz.found.items():
            q = src[fork.talk.calls]
            first = [b for b in new[kind] if len(b["messages"]) == len(q["messages"])]
            self.assertEqual(len(first), sum(r["kind"] == kind for r in rows))
            self.assertIn(q, first)                                     # `original` repeats the source's request byte for byte
            texts, cut = set(), lambda t: t[t.index("\n"):]
            for b in first:
                self.assertEqual(b["messages"][:-1], q["messages"][:-1])
                self.assertEqual(b["messages"][-1]["content"][:-1], q["messages"][-1]["content"][:-1])        # same images
                a, z = b["messages"][-1]["content"][-1]["text"], q["messages"][-1]["content"][-1]["text"]
                self.assertEqual(cut(a), cut(z))                        # same text after the result line
                texts.add(a)
            self.assertEqual(len(texts), 5)

    def test_outcomes(self):
        _, rows, *_ = self.go()
        g = {(r["kind"], r["report"]): r for r in rows}
        for c, redo in (("ok", False), ("off", True), ("off_nohint", True), ("unseen", False)):
            self.assertEqual((g["solved", c]["redo"], g["solved", c]["lost"], g["solved", c]["strict"]), (redo, redo, True), c)
            self.assertEqual(g["missed", c]["redo"], redo, c)
        self.assertEqual((g["solved", "ok"]["first"], g["solved", "off"]["first"]), ("done", "grasp"))
        self.assertGreater(g["solved", "off"]["extra_calls"], g["solved", "ok"]["extra_calls"])

    def test_held_object_is_not_frozen(self):
        sim = TF.Sim()
        H = H2(sim, list(sim.names))
        fz = RS.Freeze(H)
        H.holding["left"] = "plate"
        fz(RS.FP.Talk(calls=3, call=CALL, result=RES), False)
        self.assertEqual((fz.found, fz.seen["missed"]["usable"]), ({}, False))


class Analysis(unittest.TestCase):
    def rows(self, effect, n=60, seed=0):
        r, R = np.random.default_rng(seed), []
        for i in range(n):
            for c in RS.DEFAULT:
                redo = bool(r.random() < .1 + (effect if c == "off" else 0))
                R.append(dict(kind="solved", planner="m", report=c, rep=0, valid=True, state=f"s{i}", task=f"t{i % 20}", redo=redo, lost=redo, strict=not redo, extra_calls=1 + redo, trace="x"))
        return R

    def run_(self, R, **k):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = AN.report(R, [], **k)
        return res["solved", "m", "off", "ok", "redo"], out.getvalue()

    def test_effect_and_no_effect(self):
        x, out = self.run_(self.rows(.4))
        self.assertGreater(x[1], 0)
        self.assertIn("causes redoing: yes", out)
        false = 0
        for s in range(20):
            X = AN.table(self.rows(0, seed=s))[0]["solved", "m"].values()
            false += AN.boot([x["off"]["redo"] - x["ok"]["redo"] for x in X], [x["task"] for x in X], reps=500)[1] > 0
        self.assertLessEqual(false, 3)

    def test_incomplete_and_early(self):
        R = self.rows(.4)
        R[1]["valid"] = False
        _, out = self.run_(R, need=100)
        self.assertIn("dropped as incomplete 1", out)
        self.assertIn("not evaluated, 59 of 100", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
