"""RoboLab (Isaac Sim / Isaac Lab; DROID = Franka + Robotiq 2F-85) adapter for the TinyAstral tool layer.

Subclass of the SimplerEnv zero-shot adapter of TinyAstral: perception (SAM3 mask + camera depth), relations and motion
plans are inherited; only the robot, the camera read-out and the stepping are RoboLab specific.

Information rules (same as the other TinyAstral adapters):
  * object geometry comes only from one benchmark camera (RGB + its depth + its calibration); the table height is
    estimated from the same depth;
  * robot state = proprioception (gripper base pose and finger joint) only;
  * every motion goes through env.step with RoboLab's own absolute-IK action (15 Hz), so the official time limit and the
    official success check run on every control step;
  * no simulator object state, contact or task success is read here. success() / over are for the runner only.
Frame: robot-root frame moved so that z = 0 is the estimated table top; metres; quaternions (w, x, y, z)."""
from __future__ import annotations

import numpy as np
import torch
import transforms3d as t3d

import adapter_simplerenv as AS
from adapter_simplerenv import ARM, SimplerAdapter, _pose_mat, _wrap  # noqa: F401
from robolab.core.utils.isaaclab_compat import as_torch, quat_isaaclab_to_wxyz

CLOSED_JOINT = np.pi / 4         # finger_joint command of a closed gripper (0 = open)
TIP = 0.1628                     # gripper base -> closed fingertips (Robotiq 2F-85 data sheet, metres)
OPEN_W, CLOSED_W, SAFE_Z = 0.070, 0.004, 0.18


class RoboLabAdapter(SimplerAdapter):
    def __init__(self, env, cam, sam3_url, on_step=None):
        self.env, self.cam, self.sam3, self.on_step = env, cam, sam3_url.rstrip("/"), on_step
        self.robot = env.scene["robot"]
        self.ib = self.robot.data.body_names.index("base_link")
        self.ij = self.robot.data.joint_names.index("finger_joint")
        self.names, self.cache, self.first = [], {}, {}
        self.n_render = self.n_steps = 0
        self.inject, self.over = None, False
        self.stats = {"seg_calls": 0, "seg_s": 0.0}
        self.g_delta, self.closed_empty, self.grip = False, 0.0, 0.0
        self.obs, self._home = None, None

    # ---------------------------------------------------------------- episode
    def start_episode(self, obs):
        self.obs = obs
        self._axes_setup()
        self.cmd = self._ee_base()
        for _ in range(4):                          # the first rendered frames after a reset are not converged
            self._send(self.cmd)
        self.refresh()
        self.tz = self._estimate_table()
        self._home = self.hand_pose().tolist()
        self.R_home = self.quat_mat(self.quat_for([0, 0, -1.0], self._closing_xy()))    # straight down
        self.yaw_home = self.quat_yaw(t3d.quaternions.mat2quat(self.R_home))

    @staticmethod
    def quat_mat(q):
        return t3d.quaternions.quat2mat(np.asarray(q, float))

    def _closing_xy(self):
        c = (self._ee_base()[:3, :3] @ self.ax_c) * [1, 1, 0]
        return c / np.linalg.norm(c)

    # ---------------------------------------------------------------- robot (proprioception)
    def _body(self, i):
        """link pose in the robot-root frame."""
        d = self.robot.data
        W = np.eye(4)
        W[:3, :3] = self.quat_mat(quat_isaaclab_to_wxyz(as_torch(d.root_quat_w))[0].cpu().numpy())
        W[:3, 3] = as_torch(d.root_pos_w)[0].cpu().numpy()
        B = np.eye(4)
        B[:3, :3] = self.quat_mat(quat_isaaclab_to_wxyz(as_torch(d.body_quat_w)[:, i])[0].cpu().numpy())
        B[:3, 3] = as_torch(d.body_pos_w)[0, i].cpu().numpy()
        return np.linalg.inv(W) @ B

    def _axes_setup(self):
        """gripper base frame as documented by RoboLab: the finger pads extend along +X and close along Y."""
        self.ax_a, self.ax_c = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        self.ax_b = np.cross(self.ax_a, self.ax_c)

    def _base_M(self):
        return np.eye(4)                            # everything below is already in the robot-root frame

    def _ee_base(self):
        """TCP (closed fingertip point) pose in the robot-root frame; orientation = gripper base orientation."""
        M = self._body(self.ib)
        M[:3, 3] += M[:3, :3] @ self.ax_a * TIP
        return M

    def joint(self):
        return float(as_torch(self.robot.data.joint_pos)[0, self.ij])

    def opening(self, arm=ARM):
        return float(np.clip(1.0 - self.joint() / CLOSED_JOINT, 0.0, 1.0))

    # ---------------------------------------------------------------- control
    def _send(self, M):
        """one 15 Hz control step towards TCP pose M; a finished episode (success or time limit) ignores commands."""
        if self.over:
            return
        a = torch.zeros(1, 8, device=self.env.device)
        a[0, :3] = torch.as_tensor(M[:3, 3] - M[:3, :3] @ self.ax_a * TIP, dtype=torch.float32)
        a[0, 3:7] = torch.as_tensor(t3d.quaternions.mat2quat(M[:3, :3]), dtype=torch.float32)
        a[0, 7] = self.grip
        self.obs = self.env.step(a)[0]
        self.cmd = M
        self.n_steps += 1
        self.over = bool(self.env.all_terminated)
        if self.on_step:
            self.on_step(self)

    def _ik_ok(self, p_table, quat):
        return True                                 # differential IK: reachability shows up as the measured pose error

    def move(self, p_table, quat=None, max_steps=75, tol=0.005, rtol=0.05, lead=0.09, rlead=0.45):
        """closed loop on the measured pose: the command stays at most `lead` metres ahead of the hand."""
        T = np.eye(4)
        T[:3, 3] = np.asarray(p_table, float)[:3] + [0, 0, self.tz]
        T[:3, :3] = self.cmd[:3, :3] if quat is None else self.quat_mat(quat)
        best, stall = 9.0, 0
        for _ in range(max_steps):
            cur = self._ee_base()
            dp = T[:3, 3] - cur[:3, 3]
            ax, an = t3d.axangles.mat2axangle(T[:3, :3] @ cur[:3, :3].T)
            an = float(_wrap(an))
            e = float(np.linalg.norm(dp))
            if self.over or (e < tol and abs(an) < rtol):
                break
            s = e + 0.05 * abs(an)
            best, stall = (s, 0) if s < best - 0.0005 else (best, stall + 1)
            if stall >= 8:
                break
            C = T.copy()
            C[:3, 3] = cur[:3, 3] + dp * min(1.0, lead / max(e, 1e-9))
            C[:3, :3] = t3d.axangles.axangle2mat(ax, float(np.clip(an, -rlead, rlead))) @ cur[:3, :3]
            self._send(C)
        return float(np.linalg.norm(self.hand_pose()[:3] - np.asarray(p_table, float)[:3]))

    def _gripper(self, close, max_steps=20):
        self.grip, hold, prev, still = 1.0 if close else 0.0, self.cmd, self.joint(), 0
        for i in range(max_steps):
            self._send(hold)
            j = self.joint()
            still = still + 1 if abs(j - prev) < 0.004 else 0
            prev = j
            if self.over or (i > 3 and still >= 3):
                break
        return self.opening()

    # ---------------------------------------------------------------- sensing (one benchmark camera)
    def refresh(self):
        o = self.obs["image_obs"]
        g = lambda k: o[self.cam + k][0].cpu().numpy()  # noqa: E731
        rgb = g("")[..., :3]
        self.last_rgb = rgb.astype(np.uint8) if rgb.max() > 1.5 else (rgb * 255).astype(np.uint8)
        d = g("_depth").reshape(rgb.shape[:2]).astype(float)
        K = g("_K").astype(float)
        self.last_valid = np.isfinite(d) & (d > 0.05) & (d < 5.0)
        d = np.where(self.last_valid, d, 0.0)
        v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]] + 0.5
        self.last_xyz_gl = np.stack([(u - K[0, 2]) / K[0, 0] * d, -(v - K[1, 2]) / K[1, 1] * d, -d], -1)
        self.last_c2w = np.eye(4)
        self.last_c2w[:3, :3] = self.quat_mat(g("_quat"))
        self.last_c2w[:3, 3] = g("_pos")
        self.n_render += 1

    def _estimate_table(self):
        """dominant horizontal surface in the arm's workspace (camera depth only)."""
        p = self._to_table(self.last_xyz_gl[self.last_valid].reshape(-1, 3))
        s = (p[:, 0] > 0.25) & (p[:, 0] < 0.85) & (np.abs(p[:, 1]) < 0.45) & (np.abs(p[:, 2]) < 0.35)
        h, e = np.histogram(p[s, 2], bins=np.arange(-0.35, 0.35, 0.005))
        z = p[s, 2]
        return float(np.median(z[np.abs(z - (e[np.argmax(h)] + 0.0025)) < 0.006]))

    # ---------------------------------------------------------------- grasp height for this gripper
    def grasp_plan(self, obj, arm=ARM, pre_dist=0.1, depth=0.0, grip=0.0, contact=None):
        """inherited top grasp; the finger pads (not only their tips) have to cover the object: closing point at 60 % of
        its height, at most 4 cm deep (palm clearance)."""
        o = self.get(obj)
        if o is None:
            return None
        h = float(o["pts"][:, 2].max()) - max(float(o["min"][2]), 0.0)
        self.grasp_frac = float(np.clip(0.6 * h, 0.01, 0.04)) / max(float(o["pts"][:, 2].max() - o["min"][2]), 1e-3)
        return super().grasp_plan(obj, arm, pre_dist, depth, grip, contact)

    # ---------------------------------------------------------------- runner only (never shown to the planner)
    def success(self):
        return bool(self.over and self.env.get_env_results()[0]["success"])
