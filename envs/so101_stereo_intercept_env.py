#!/usr/bin/env python3
"""
Gymnasium environment for SO-101 Active Stereo Moving Target Intercept in MuJoCo.

Observation (28-dim float32):
  - qpos (6): current joint angles (rad)
  - qvel (6): scaled joint velocities (rad/s * 0.2)
  - gripper_tip_pos (3): 3D end-effector tip position in world/base frame
  - stereo_obs (11):
      - [u_L, v_L, u_R, v_R] (4): normalized image plane coords in [-1.5, 1.5]
      - disparity (1): u_L - u_R
      - stereo_depth_est (1): estimated depth along stereo forward axis (m)
      - [du_center, dv_center, d_disparity] (3): per-step image velocity & disparity rate
      - [vis_L, vis_R] (2): binary visibility flags {0.0, 1.0}
  - state_meta (2): [normalized_gripper_angle, time_remaining_frac]

Action (6-dim Box[-1, 1]):
  - Joint position deltas scaled by max_delta_rad (0.07 rad/step) applied to position actuators.
"""

from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


DEFAULT_XML_PATH = Path(__file__).resolve().parent.parent / "assets" / "so101_dual_cam_scene.xml"

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

OBSERVATION_POSE = np.array(
    [0.0, np.radians(-68.3), np.radians(32.8), np.radians(74.8), 0.0, np.radians(20.0)],
    dtype=np.float64,
)


class SO101StereoInterceptEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: Optional[str] = None,
        render_mode: Optional[str] = None,
        max_episode_steps: int = 150,
        frame_skip: int = 10,
        max_delta_rad: float = 0.07,
        target_speed_range: Tuple[float, float] = (0.03, 0.09),
        render_width: int = 320,
        render_height: int = 240,
    ):
        super().__init__()
        self.xml_path = str(xml_path or DEFAULT_XML_PATH)
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.frame_skip = frame_skip
        self.max_delta_rad = max_delta_rad
        self.target_speed_range = target_speed_range
        self.render_width = render_width
        self.render_height = render_height

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        # Cache joint / actuator / site / camera IDs
        self._jnt_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        self._qadr = np.array([self.model.jnt_qposadr[j] for j in self._jnt_ids], dtype=int)
        self._vadr = np.array([self.model.jnt_dofadr[j] for j in self._jnt_ids], dtype=int)
        self._act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in JOINT_NAMES],
            dtype=int,
        )
        self._ctrl_low = self.model.actuator_ctrlrange[self._act_ids, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[self._act_ids, 1].copy()

        cube_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_cube_joint")
        self._cube_qadr = int(self.model.jnt_qposadr[cube_jid])
        self._cube_vadr = int(self.model.jnt_dofadr[cube_jid])

        self._tip_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper_tip")
        self._cube_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_center")
        self._cam_l_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_left")
        self._cam_r_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_right")

        self._fovy_l = float(self.model.cam_fovy[self._cam_l_id])
        self._fovy_r = float(self.model.cam_fovy[self._cam_r_id])
        self._aspect = float(self.render_width) / float(self.render_height)

        # Action & Observation spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(28,), dtype=np.float32)

        # Workspace bounds for moving target
        self._ws_x = (0.20, 0.36)
        self._ws_y = (-0.15, 0.15)

        # Episode state
        self._step_count = 0
        self._target_vel = np.zeros(2, dtype=np.float64)
        self._pinned = False
        self._prev_action = np.zeros(6, dtype=np.float32)
        self._prev_dist_3d = 0.0
        self._last_uv = np.zeros(4, dtype=np.float64)
        self._prev_u_center = 0.0
        self._prev_v_center = 0.0
        self._prev_disp = 0.0
        self._last_depth_est = 0.3

        self._renderer = None

    def _project_cam(self, cam_id: int, fovy_deg: float, point_world: np.ndarray):
        cam_pos = self.data.cam_xpos[cam_id]
        cam_rot = self.data.cam_xmat[cam_id].reshape(3, 3)
        p_cam = cam_rot.T @ (point_world - cam_pos)

        fwd_depth = float(-p_cam[2])
        tan_y = np.tan(0.5 * np.radians(fovy_deg))
        tan_x = self._aspect * tan_y

        if fwd_depth <= 0.02:
            return 0.0, 0.0, max(fwd_depth, 0.0), 0.0

        u_raw = float(p_cam[0] / (fwd_depth * tan_x))
        v_raw = float(-p_cam[1] / (fwd_depth * tan_y))
        vis = 1.0 if (-1.0 <= u_raw <= 1.0 and -1.0 <= v_raw <= 1.0 and fwd_depth > 0.03) else 0.0
        u = float(np.clip(u_raw, -1.5, 1.5))
        v = float(np.clip(v_raw, -1.5, 1.5))
        return u, v, fwd_depth, vis

    def _compute_stereo_features(self, update_history: bool = True):
        cube_pos = self.data.site_xpos[self._cube_sid]
        u_l, v_l, d_l, vis_l = self._project_cam(self._cam_l_id, self._fovy_l, cube_pos)
        u_r, v_r, d_r, vis_r = self._project_cam(self._cam_r_id, self._fovy_r, cube_pos)

        # Hold last seen coordinates for any eye that lost sight of the target
        if vis_l > 0.5:
            self._last_uv[0], self._last_uv[1] = u_l, v_l
        else:
            u_l, v_l = self._last_uv[0], self._last_uv[1]

        if vis_r > 0.5:
            self._last_uv[2], self._last_uv[3] = u_r, v_r
        else:
            u_r, v_r = self._last_uv[2], self._last_uv[3]

        disp = float(u_l - u_r)
        u_center = 0.5 * (u_l + u_r)
        v_center = 0.5 * (v_l + v_r)

        if vis_l > 0.5 and vis_r > 0.5:
            depth_est = float(np.clip(0.5 * (d_l + d_r), 0.0, 1.5))
            self._last_depth_est = depth_est
        elif vis_l > 0.5:
            depth_est = float(np.clip(d_l, 0.0, 1.5))
            self._last_depth_est = depth_est
        elif vis_r > 0.5:
            depth_est = float(np.clip(d_r, 0.0, 1.5))
            self._last_depth_est = depth_est
        else:
            depth_est = self._last_depth_est

        du = float(np.clip((u_center - self._prev_u_center) * 5.0, -1.5, 1.5))
        dv = float(np.clip((v_center - self._prev_v_center) * 5.0, -1.5, 1.5))
        ddisp = float(np.clip((disp - self._prev_disp) * 5.0, -1.5, 1.5))

        if update_history:
            self._prev_u_center = u_center
            self._prev_v_center = v_center
            self._prev_disp = disp

        stereo_vec = np.array(
            [u_l, v_l, u_r, v_r, disp, depth_est, du, dv, ddisp, vis_l, vis_r],
            dtype=np.float32,
        )
        return stereo_vec, (u_center, v_center, vis_l, vis_r, disp, depth_est)

    def _get_obs(self, update_history: bool = True) -> Tuple[np.ndarray, tuple]:
        qpos = self.data.qpos[self._qadr].astype(np.float32)
        qvel = (self.data.qvel[self._vadr] * 0.2).astype(np.float32)
        tip_pos = self.data.site_xpos[self._tip_sid].astype(np.float32)

        stereo_vec, stereo_meta = self._compute_stereo_features(update_history=update_history)

        grip_norm = float(
            (qpos[5] - self._ctrl_low[5]) / max(self._ctrl_high[5] - self._ctrl_low[5], 1e-6)
        )
        time_rem = float(1.0 - self._step_count / max(self.max_episode_steps, 1))
        meta_vec = np.array([grip_norm, time_rem], dtype=np.float32)

        obs = np.concatenate([qpos, qvel, tip_pos, stereo_vec, meta_vec], axis=0)
        return obs, stereo_meta

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Slight pose jitter on reset for exploration robustness
        pose_jitter = self.np_random.uniform(-0.04, 0.04, size=6)
        pose_jitter[5] = 0.0
        init_q = np.clip(OBSERVATION_POSE + pose_jitter, self._ctrl_low, self._ctrl_high)
        self.data.qpos[self._qadr] = init_q
        self.data.qvel[self._vadr] = 0.0
        self.data.ctrl[self._act_ids] = init_q

        # Sample target initial position & planar velocity
        x0 = float(self.np_random.uniform(0.22, 0.34))
        y0 = float(self.np_random.uniform(-0.12, 0.12))
        self.data.qpos[self._cube_qadr : self._cube_qadr + 3] = np.array([x0, y0, 0.015])
        self.data.qpos[self._cube_qadr + 3 : self._cube_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        speed = float(self.np_random.uniform(self.target_speed_range[0], self.target_speed_range[1]))
        angle = float(self.np_random.uniform(-np.pi, np.pi))
        self._target_vel = np.array([speed * np.cos(angle), speed * np.sin(angle)], dtype=np.float64)
        self.data.qvel[self._cube_vadr : self._cube_vadr + 2] = self._target_vel
        self.data.qvel[self._cube_vadr + 2 :] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._pinned = False
        self._prev_action = np.zeros(6, dtype=np.float32)

        tip_pos = self.data.site_xpos[self._tip_sid]
        cube_pos = self.data.site_xpos[self._cube_sid]
        self._prev_dist_3d = float(np.linalg.norm(tip_pos - cube_pos))

        # Initialize stereo history cleanly
        u_l, v_l, d_l, vis_l = self._project_cam(self._cam_l_id, self._fovy_l, cube_pos)
        u_r, v_r, d_r, vis_r = self._project_cam(self._cam_r_id, self._fovy_r, cube_pos)
        self._last_uv = np.array([u_l, v_l, u_r, v_r], dtype=np.float64)
        self._prev_u_center = 0.5 * (u_l + u_r)
        self._prev_v_center = 0.5 * (v_l + v_r)
        self._prev_disp = u_l - u_r
        self._last_depth_est = float(np.clip(0.5 * (d_l + d_r), 0.05, 1.5))

        obs, stereo_meta = self._get_obs(update_history=True)
        info = {
            "dist_3d": self._prev_dist_3d,
            "is_success": False,
            "vis_both": float(stereo_meta[2] * stereo_meta[3]),
        }
        return obs, info

    def _update_target_motion(self, dist_3d: float):
        if dist_3d < 0.03:
            self._pinned = True

        cube_pos = self.data.qpos[self._cube_qadr : self._cube_qadr + 3]
        if cube_pos[0] <= self._ws_x[0] and self._target_vel[0] < 0.0:
            self._target_vel[0] *= -1.0
        elif cube_pos[0] >= self._ws_x[1] and self._target_vel[0] > 0.0:
            self._target_vel[0] *= -1.0

        if cube_pos[1] <= self._ws_y[0] and self._target_vel[1] < 0.0:
            self._target_vel[1] *= -1.0
        elif cube_pos[1] >= self._ws_y[1] and self._target_vel[1] > 0.0:
            self._target_vel[1] *= -1.0

        if not self._pinned:
            self.data.qvel[self._cube_vadr : self._cube_vadr + 2] = self._target_vel

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._step_count += 1

        # Apply incremental joint control
        delta_q = action.astype(np.float64) * self.max_delta_rad
        new_ctrl = np.clip(self.data.ctrl[self._act_ids] + delta_q, self._ctrl_low, self._ctrl_high)
        self.data.ctrl[self._act_ids] = new_ctrl

        # Step physics with target motion maintenance
        tip_pos = self.data.site_xpos[self._tip_sid]
        cube_pos = self.data.site_xpos[self._cube_sid]
        pre_dist = float(np.linalg.norm(tip_pos - cube_pos))
        for _ in range(self.frame_skip):
            self._update_target_motion(pre_dist)
            mujoco.mj_step(self.model, self.data)

        obs, stereo_meta = self._get_obs(update_history=True)
        u_center, v_center, vis_l, vis_r, disp, depth_est = stereo_meta

        tip_pos = self.data.site_xpos[self._tip_sid]
        cube_pos = self.data.site_xpos[self._cube_sid]
        dist_3d = float(np.linalg.norm(tip_pos - cube_pos))

        # Reward shaping
        r_dist = 0.6 * float(np.exp(-6.0 * dist_3d)) + 15.0 * (self._prev_dist_3d - dist_3d)
        vis_both = float(vis_l * vis_r)
        r_stereo_gaze = (
            0.25 * vis_both * float(np.exp(-1.5 * (u_center ** 2 + v_center ** 2)))
            - 0.2 * (1.0 - vis_both)
        )

        is_success = dist_3d < 0.032
        r_intercept = (150.0 + 0.5 * (self.max_episode_steps - self._step_count)) if is_success else 0.0

        r_smooth = -0.02 * float(np.sum((action - self._prev_action) ** 2))
        r_table = -1.0 if (tip_pos[2] < 0.005 and dist_3d > 0.04) else 0.0

        reward = float(r_dist + r_stereo_gaze + r_intercept + r_smooth + r_table)

        self._prev_dist_3d = dist_3d
        self._prev_action = action.copy()

        terminated = bool(is_success)
        truncated = bool(self._step_count >= self.max_episode_steps)

        info = {
            "dist_3d": dist_3d,
            "is_success": is_success,
            "vis_both": vis_both,
            "vis_l": float(vis_l),
            "vis_r": float(vis_r),
            "disparity": disp,
            "depth_est": depth_est,
            "r_dist": r_dist,
            "r_stereo_gaze": r_stereo_gaze,
            "r_intercept": r_intercept,
        }
        return obs, reward, terminated, truncated, info

    def render_camera(self, camera_name: str = "cam_overview") -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render().copy()

    def render(self):
        if self.render_mode == "rgb_array":
            return self.render_camera("cam_overview")
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

