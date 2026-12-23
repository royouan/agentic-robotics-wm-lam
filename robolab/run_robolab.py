#!/usr/bin/env python
"""RoboLab zero-shot driver for the TinyAstral harness (planner loop, prompt and tool layer unchanged).

  run_robolab.py --task BananaInBowlTask --out DIR [--url URL] [--sam3 URL] [--episodes N] [--cap 25]
                 [--calls FILE.json]      # scripted tool calls [[name, args], ...] instead of the model
                 + Isaac Lab launcher arguments (--headless --device cuda:0 --kit_args=...)

Protocol: RoboLab's DROID robot, scene, time limit and success check are used as they are; the action is RoboLab's own
absolute end-effector IK. The environment stops at success or at the time limit, whichever comes first (as in RoboLab's
evaluation loop); simulated time does not run while the planner thinks. The planner sees one camera and never the score."""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2  # noqa: F401  (must be imported before isaaclab)
from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--episodes", type=int, default=1)
ap.add_argument("--url", default="http://127.0.0.1:18502/v1")
ap.add_argument("--sam3", default="http://127.0.0.1:18415")
ap.add_argument("--model", default="qwen")
ap.add_argument("--cap", type=int, default=25)
ap.add_argument("--cam", default="over_shoulder_left_camera")
ap.add_argument("--calls", default=None)
ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=4096)
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.enable_cameras = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TINYASTRAL_REPO", HERE.parent / "repo"))
for p in (HERE, REPO / "zeroshot" / "simplerenv", REPO / "zeroshot"):
    sys.path.append(str(p))
sys.argv = sys.argv[:1]
import run_simplerenv as RS  # noqa: E402  (its driver class, prompt and tool profile are reused)
import zs_common as ZC  # noqa: E402

HM, HU = RS.HM, RS.HU

import robolab.constants  # noqa: E402
from robolab.constants import DEFAULT_TASK_SUBFOLDERS, TASK_DIR, set_output_dir  # noqa: E402
from robolab.core.environments.factory import auto_discover_and_create_cfgs, get_envs  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402
from robolab.core.logging.results import get_all_env_events  # noqa: E402
from robolab.core.observations.observation_utils import generate_image_obs_from_cameras, generate_obs_cfg  # noqa: E402
from robolab.core.task.instruction import primary_instruction  # noqa: E402
from robolab.core.utils.video_utils import VideoWriter  # noqa: E402
from robolab.robots.droid import DroidCfg, DroidIKActionCfg, ProprioceptionObservationCfg, contact_gripper  # noqa: E402
from robolab.variations import camera as RC  # noqa: E402
from robolab.variations.backgrounds import HomeOfficeBackgroundCfg  # noqa: E402
from robolab.variations.lighting import SphereLightCfg  # noqa: E402

import adapter_robolab as AR  # noqa: E402

CAMS = {"over_shoulder_left_camera": RC.OverShoulderLeftCameraCfg, "over_shoulder_right_camera": RC.OverShoulderRightCameraCfg,
        "head_camera": RC.HeadCameraCfg}


def register(task, cam):
    """RoboLab's DROID registration with the absolute-IK action and depth on the planner camera."""
    c = RC.with_depth(CAMS[cam])
    obs = generate_obs_cfg({"image_obs": generate_image_obs_from_cameras([c])(), "proprio_obs": ProprioceptionObservationCfg(),
                            "viewport_cam": generate_image_obs_from_cameras([RC.EgocentricMirroredCameraCfg])()})
    auto_discover_and_create_cfgs(
        task_dir=TASK_DIR, task_subdirs=DEFAULT_TASK_SUBFOLDERS, tasks=task, pattern="*.py", env_prefix="", env_postfix="",
        observations_cfg=obs(), actions_cfg=DroidIKActionCfg(), robot_cfg=DroidCfg, camera_cfg=[c, RC.EgocentricMirroredCameraCfg],
        lighting_cfg=SphereLightCfg, background_cfg=HomeOfficeBackgroundCfg, contact_gripper=contact_gripper,
        lazy_sensor_update=False, dt=1 / 120, render_interval=8, decimation=8, seed=1)


class Driver(RS.SimplerDriver):
    cap_end = "call_limit"

    def trace(self):
        if self.A.over:                              # success or time limit: RoboLab ends the episode here
            self.cap, self.cap_end = 0, "env_success" if self.A.success() else "env_time_limit"
        return {"env_steps": self.A.n_steps}


def episode(env, cfg, k, flags, system):
    d = Path(a.out) / f"{a.task}__k{k:03d}"
    d.mkdir(parents=True, exist_ok=True)
    set_output_dir(str(d))
    env.output_dir = str(d)
    t0 = time.time()
    env.reset_eval_state()
    env.reset()
    obs, _ = env.reset()
    env.recorder_manager.set_hdf5_file(f"run_{k}.hdf5")
    env.recorder_manager.set_episode_index(0, env_ids=[0])
    vw = VideoWriter(str(d / "video.mp4"), 15)

    def frame(A):
        l = A.obs["image_obs"][a.cam][0].cpu().numpy()[::2, ::2]
        r = A.obs["viewport_cam"]["egocentric_mirrored_camera"][0].cpu().numpy()
        vw.write(np.concatenate([l, cv2.resize(r, (l.shape[1], l.shape[0]))], 1))

    A = AR.RoboLabAdapter(env, a.cam, a.sam3, on_step=frame)
    A.start_episode(obs)
    print(f"[adapter] table z {A.tz:.3f}  home tcp {np.round(A.hand_pose(), 3).tolist()}  axes a {A.ax_a} c {A.ax_c}", flush=True)
    _, instr = primary_instruction(cfg.instruction)
    D = Driver(A, instr, d, a.cap, system)
    prof = {**RS.simpler_profile(), "closed_w": AR.CLOSED_W, "open_w": AR.OPEN_W, "safe_z": AR.SAFE_Z, "retry": 1}
    H = HM.make_harness(RS.BENCH, A, prof, flags)
    replay = [tuple(x) for x in json.loads(Path(a.calls).read_text())] if a.calls else None
    S = HM.run_loop(D, H, a.url, a.model, 1, a.max_tokens, replay=replay)
    ZC.check_sent(S, system)
    n_end = A.n_steps
    for _ in range(30):                              # let the scene settle for 2 s after the agent stopped
        A._send(A.cmd)
    vw.release()
    A.refresh()
    HU._jpg(A.rgb(), d / "img" / "final.jpg", 90)
    r = env.get_env_results()[0]
    res = {"task": a.task, "episode": k, "instruction": instr, "success": bool(r["success"]), "end_reason": S["end"],
           "calls": S["n_actions"], "env_steps_at_stop": n_end, "env_steps": A.n_steps, "env_step_limit": int(env.max_episode_length),
           "seconds": round(time.time() - t0, 1), "llm_s": round(S["llm_s"], 1), "seg_calls": A.stats["seg_calls"],
           "seg_s": round(A.stats["seg_s"], 1), "table_z": round(A.tz, 4), "objects": list(A.names), "camera": a.cam,
           "model": "scripted" if replay else a.model, "infra_error": S.get("infra_error")}
    ev = (get_all_env_events(env) or [[]])[0]
    (d / "episode.json").write_text(json.dumps({**res, "system": system, "steps": S["steps"], "usage": S["usage"], "events": ev}, default=str
                                               if replay else lambda x: HU.jdefault(x) if hasattr(x, "__len__") or hasattr(x, "__float__") else str(x)))
    (d / "result.json").write_text(json.dumps(res))
    ZC.tag(d, HM, RS.BENCH, flags, "default", system, __file__)
    for s in S["steps"]:
        print(f"[{s['k']}] {json.dumps(s.get('call'))} -> {json.dumps(s.get('result'), default=str)[:420]}  steps={(s.get('trace') or {}).get('env_steps')}", flush=True)
    print("RESULT", json.dumps(res), flush=True)


def main():
    robolab.constants.VERBOSE = False
    set_output_dir(a.out)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    register(a.task, a.cam)
    env, cfg = create_env(get_envs(task=a.task)[0], device=a.device, num_envs=1, use_fabric=True, policy="tinyastral")
    flags, _ = ZC.gen_flags(HM, RS.BENCH, None)
    system = RS.harness_system(flags)
    for k in range(a.episodes):
        episode(env, cfg, k, flags, system)


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)                                     # Isaac Sim can hang while closing
