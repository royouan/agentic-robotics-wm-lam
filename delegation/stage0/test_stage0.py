import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detectors as D, normalize as N, snapshot_check as C


def ep(steps, strict=False, bench="robotwin", task="t"):
    """steps: (tool, args, result, sim)"""
    raw = dict(finished_reason="model_done", success=strict, oracle_success=strict or any(s[3] for s in steps), end_reason="model_done", success_ever=False,
               steps=[dict(k=i, call=dict(name=n, arguments=a) if n else None, result=r, success_after=s) for i, (n, a, r, s) in enumerate(steps)])
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f: json.dump(raw, f)
    try: return N.episode(f.name, bench, "m", task, "e")
    finally: os.unlink(f.name)


A = lambda o="cup", arm="left": dict(arm=arm, object=o); R = lambda c, arm="left": {arm: dict(code=c)}; g = lambda c="OK", **k: ("grasp", A(**k), R(c, k.get("arm", "left")), False)
pl = lambda c="OK", s=False: ("place", dict(A(), ref="plate"), R(c), s); done = lambda ok, s: ("done", dict(checks=[]), dict(all_pass=ok, checks=[]), s); ver = lambda ok, s=False: ("verify", dict(checks=[]), dict(all_pass=ok, checks=[]), s)
ev = lambda f, e: [(i, bool(b)) for i, b, _ in f(e)]


class T(unittest.TestCase):
    def test_dp1(self):
        self.assertEqual(ev(D.dp1_post_grasp, ep([g("EMPTY_GRASP"), g(), pl()])), [(0, True), (1, False)])
        self.assertEqual(ev(D.dp1_post_grasp, ep([g("NOT_SEEN"), g("UNREACHABLE")])), [])                    # the fingers never closed
        self.assertEqual(ev(D.dp1_post_grasp, ep([g(), g()])), [(0, True), (1, False)])                       # OK, then grasped again
        self.assertEqual(ev(D.dp1_post_grasp, ep([g(), pl(), g()])), [(0, False), (2, False)])                # released in between: not a failed grasp
    def test_dp2(self):
        self.assertEqual(ev(D.dp2_release, ep([g(), pl("OFF_TARGET")])), [(1, True)]); self.assertEqual(ev(D.dp2_release, ep([g(), pl(), ver(False)])), [(1, True)])
        self.assertEqual(ev(D.dp2_release, ep([g(), pl(), done(True, True)])), [(1, False)]); self.assertEqual(ev(D.dp2_release, ep([g(), pl("UNREACHABLE")])), [])   # still in hand
    def test_dp3(self):
        self.assertEqual(ev(D.dp3_recovery, ep([g("UNREACHABLE"), g("UNREACHABLE"), g()])), [(0, True)]); self.assertEqual(ev(D.dp3_recovery, ep([g("SLIPPED"), g(), pl("OFF_TARGET"), g()])), [(0, False), (2, False)])
        look = ("locate", dict(objects=["cup"]), dict(objects=dict(cup=dict(visible=False))), False); self.assertEqual(ev(D.dp3_recovery, ep([look, look, g()])), [])
        mv = lambda x: ("move", dict(arm="left", dx=x, dy=0, dz=0), R("PLAN_FAIL"), False); self.assertEqual(ev(D.dp3_recovery, ep([mv(10), mv(11)])), [(0, True)]); self.assertEqual(ev(D.dp3_recovery, ep([mv(10), mv(20)])), [(0, False)])
    def test_dp4(self):
        self.assertEqual(ev(D.dp4_termination, ep([pl(s=True), done(True, True)], True)), [(1, False)]); self.assertEqual(ev(D.dp4_termination, ep([pl(), done(True, False)])), [(1, True)])
        self.assertEqual(ev(D.dp4_termination, ep([pl(s=True), g(), done(True, False)])), [(0, True), (2, True)])
        for strict in (True, False): self.assertEqual(ev(D.dp4_termination, ep([pl(s=True), ("lift", A(), R("OK"), True), done(True, True)], strict)), [(0, False), (2, False)])      # must not depend on the final result
    def test_dp5(self): self.assertEqual(ev(D.dp5_arm_choice, ep([g("UNREACHABLE"), g("OK", arm="right"), ("handover", dict(object="cup", to_arm="left"), dict(code="HANDOVER_FAIL"), False)])), [(1, False), (2, True)])
    def test_bimanual(self):
        two = [dict(name="grasp", arguments=A()), dict(name="grasp", arguments=A("lid", "right"))]
        self.assertEqual(ev(D.dp1_post_grasp, ep([("bimanual", dict(calls=two), {**R("OK"), **R("EMPTY_GRASP", "right")}, False)])), [(0, False), (0, True)])
        self.assertEqual(ev(D.dp3_recovery, ep([("bimanual", two, dict(code="ERROR", why="list"), False)])), [(0, False)])      # malformed call from the untrained model
    def test_snapshot(self):
        e = ep([g(), pl()]); self.assertFalse(C.check(e, 0)[0]); self.assertTrue(C.check(e, 1)[0]); self.assertFalse(C.check(ep([g(), pl()], task="put_bottles_dustbin"), 1)[0])


if __name__ == "__main__": unittest.main()
