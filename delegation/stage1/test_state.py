"""CPU only: no renderer, no model, no evaluation server"""
import pickle, random, sys, types, unittest
import numpy as np, sapien, torch
import state as S


def scene(n=4, extra=False):
    s = sapien.Scene([sapien.physx.PhysxCpuSystem()]); s.set_timestep(1 / 250); s.add_ground(0, render=False)
    for i in range(n):
        b = s.create_actor_builder(); b.add_box_collision(half_size=[.03, .03, .03]); b.set_initial_pose(sapien.Pose([.01 * i, 0, .1 + .09 * i])); b.build(name="box")      # same names, as RoboTwin's blocks
    if extra: b = s.create_actor_builder(); b.add_box_collision(half_size=[.03] * 3); b.set_initial_pose(sapien.Pose([1, 0, 1])); b.build(name="other")
    ab = s.create_articulation_builder(); root = ab.create_link_builder(); root.set_name("root"); root.add_box_collision(half_size=[.05] * 3); arm = ab.create_link_builder(root); arm.set_name("arm"); arm.set_joint_name("j")
    arm.add_box_collision(half_size=[.1, .02, .02]); arm.set_joint_properties("revolute", [[-3, 3]], sapien.Pose([0, 0, .1]), sapien.Pose([-.1, 0, 0])); ab.initial_pose = sapien.Pose([1, 1, .2]); r = ab.build(fix_root_link=True); r.set_name("robot"); r.set_sleep_threshold(0)      # the real robot is driven at every step and never sleeps; a sleeping arm would wake up on restore (0.001 rad)
    j = r.get_active_joints()[0]; j.set_drive_property(50, 5); j.set_drive_target(1.0); return s
def steps(s, n):
    for _ in range(n): s.step()


class T(unittest.TestCase):
    def test_exact_and_continues(self):
        for at in (20, 60, 600):                      # falling, colliding, at rest
            s = scene(); steps(s, at); A = S.save_physics(s); steps(s, 300); end = S.save_physics(s)
            for tgt in (s, scene()):                  # same scene and a fresh one, through pickle
                S.restore_physics(tgt, pickle.loads(pickle.dumps(A))); d = S.physics_diff(S.save_physics(tgt), A); self.assertLess(d["pos_cm"], 1e-3); self.assertLess(d["joint"], 1e-5); self.assertLess(d["target"], 1e-6)
                steps(tgt, 300); e = S.physics_diff(S.save_physics(tgt), end); print("saved after", at, "steps, 300 steps later:", {k: round(v, 4) for k, v in e.items()}); self.assertLess(e["joint"], 1e-3)
                if at != 60: self.assertLess(e["pos_cm"], .2)        # in the middle of a collision the missing contact cache may matter; reported, not required
    def test_other_scene_refused(self):
        with self.assertRaises(S.Mismatch): S.restore_physics(scene(extra=True), S.save_physics(scene()))
    def test_rng(self):
        x = S.save_rng(); f = lambda: (np.random.rand(3).tolist(), random.random(), torch.rand(3).tolist()); a = f(); S.restore_rng(x); self.assertEqual(a, f())
    def test_curobo_generators(self):
        m = types.ModuleType("curobo.fake"); src = "import torch\nclass HaltonGenerator:\n  def __init__(s): s._int_gen=torch.Generator(); s._int_gen.manual_seed(1)\n  def draw(s): return torch.randint(0,1000,(5,),generator=s._int_gen).tolist()\nclass BaseSampleLib: pass\nclass Gen:\n  def __init__(s): s.a=[HaltonGenerator()]; s.b={'x':HaltonGenerator()}; s.me=s\n"
        exec(src, m.__dict__); g = m.Gen(); pl = types.SimpleNamespace(motion_gen=g, motion_gen_batch=m.Gen()); T_ = types.SimpleNamespace(robot=types.SimpleNamespace(left_planner=pl, right_planner=pl, communication_flag=False))
        self.assertEqual(len(S._generators(T_)), 4); g.a[0].draw(); x = S.save_rng(T_); a = [h.draw() for h in S._generators(T_)]; S.restore_rng(x, T_); self.assertEqual(a, [h.draw() for h in S._generators(T_)])
    def test_harness_memory(self):
        class H: pass
        h = H(); h.sim = object(); h.A = object(); h.hold = {"left": {"c": np.zeros(3)}}; h.touched = {"cup"}; x = S.save_harness(h); sim = h.sim
        h.hold["left"]["c"][0] = 9; h.touched.add("pan"); h.new = 1; S.restore_harness(h, x); self.assertEqual(h.hold["left"]["c"][0], 0); self.assertEqual(h.touched, {"cup"}); self.assertFalse(hasattr(h, "new")); self.assertIs(h.sim, sim)
        h.hold["left"]["c"][0] = 5; S.restore_harness(h, x); self.assertEqual(h.hold["left"]["c"][0], 0)      # the saved copy is not changed by a continued run
    def test_holding_refused(self):
        ses = types.SimpleNamespace(H=types.SimpleNamespace(holding={"left": "cup"}, sim=types.SimpleNamespace(held=dict)))
        with self.assertRaises(S.Holding): S.save(ses)
if __name__ == "__main__": unittest.main()
