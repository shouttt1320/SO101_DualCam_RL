#!/usr/bin/env python3
"""
Gymnasium environment for SO-101 Dual-Camera Pick-and-Place in MuJoCo.

Step 2 Focus:
  - Observation space (34-dim): robot proprioception + dual-camera stereo features
    for both the red cube and the left black box + physical grasp/box sensors.
  - Physical contact detection via MuJoCo data.contact (col_fixed_jaw & col_moving_jaw).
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
    [0.0, np.radians(-68.3), np.radians(32.8), np.radians(74.8), 0.0, np.radians(40.0)],
    dtype=np.float64,
)


class SO101PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: Optional[str] = None,
        render_mode: Optional[str] = None,
        max_episode_steps: int = 250,
        frame_skip: int = 10,
        max_delta_rad: float = 0.07,
        curriculum_grasp_prob: float = 0.0,
        render_width: int = 320,
        render_height: int = 240,
    ):
        super().__init__()
        self.xml_path = str(xml_path or DEFAULT_XML_PATH)
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.frame_skip = frame_skip
        self.max_delta_rad = max_delta_rad
        self.curriculum_grasp_prob = curriculum_grasp_prob
        self.render_width = render_width
        self.render_height = render_height

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        # Robot joints & actuators
        self._jnt_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        self._qadr = np.array([self.model.jnt_qposadr[j] for j in self._jnt_ids], dtype=int)
        self._vadr = np.array([self.model.jnt_dofadr[j] for j in self._jnt_ids], dtype=int)
        self._act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in JOINT_NAMES],
            dtype=int,
        )
        self._ctrl_low = self.model.actuator_ctrlrange[self._act_ids, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[self._act_ids, 1].copy()

        # Cube freejoint & sites
        cube_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_cube_joint")
        self._cube_qadr = int(self.model.jnt_qposadr[cube_jid])
        self._cube_vadr = int(self.model.jnt_dofadr[cube_jid])

        self._pinch_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")
        self._cube_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_center")
        self._box_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "box_center")

        # Geom IDs for physical grasp and table collision detection
        self._fixed_jaw_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_fixed_jaw")
        self._moving_jaw_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_moving_jaw")
        self._wrist_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_wrist")
        self._cube_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_cube_geom")
        self._table_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self._robot_table_gids = {self._wrist_gid}
        self._jaw_gids = {self._fixed_jaw_gid, self._moving_jaw_gid}

        # Stereo cameras
        self._cam_l_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_left")
        self._cam_r_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_right")
        self._fovy_l = float(self.model.cam_fovy[self._cam_l_id])
        self._fovy_r = float(self.model.cam_fovy[self._cam_r_id])
        self._aspect = float(self.render_width) / float(self.render_height)

        # Spaces (32-dim Sim-to-Real compatible observation)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(32,), dtype=np.float32)

        # Episode state
        self._step_count = 0
        self._last_cube_uv = np.zeros(4, dtype=np.float64)
        self._last_box_uv = np.zeros(4, dtype=np.float64)
        self._prev_dist_pinch_cube = 0.0
        self._prev_cube_z = 0.015
        self._prev_dist_cube_box = 0.0
        self._min_release_z = self.RELEASE_Z
        self._carry_armed = False
        self._prev_action = np.zeros(6, dtype=np.float32)
        self._got_grasp_bonus = False
        self._got_lift_bonus = False
        self._got_over_box_bonus = False
        self._renderer = None

    def _project_cam(self, cam_id: int, fovy_deg: float, point_world: np.ndarray):
        cam_pos = self.data.cam_xpos[cam_id]
        cam_rot = self.data.cam_xmat[cam_id].reshape(3, 3)
        p_cam = cam_rot.T @ (point_world - cam_pos)

        fwd_depth = float(-p_cam[2])
        tan_y = np.tan(0.5 * np.radians(fovy_deg))
        tan_x = self._aspect * tan_y

        if fwd_depth <= 0.02:
            return 0.0, 0.0, 0.0

        u_raw = float(p_cam[0] / (fwd_depth * tan_x))
        v_raw = float(-p_cam[1] / (fwd_depth * tan_y))
        vis = 1.0 if (-1.0 <= u_raw <= 1.0 and -1.0 <= v_raw <= 1.0 and fwd_depth > 0.03) else 0.0
        u = float(np.clip(u_raw, -1.5, 1.5))
        v = float(np.clip(v_raw, -1.5, 1.5))
        return u, v, vis

    def _compute_stereo_target(self, point_world: np.ndarray, last_uv: np.ndarray) -> np.ndarray:
        u_l, v_l, vis_l = self._project_cam(self._cam_l_id, self._fovy_l, point_world)
        u_r, v_r, vis_r = self._project_cam(self._cam_r_id, self._fovy_r, point_world)

        if vis_l > 0.5:
            last_uv[0], last_uv[1] = u_l, v_l
        else:
            u_l, v_l = last_uv[0], last_uv[1]

        if vis_r > 0.5:
            last_uv[2], last_uv[3] = u_r, v_r
        else:
            u_r, v_r = last_uv[2], last_uv[3]

        disp = float(u_l - u_r)
        return np.array([u_l, v_l, u_r, v_r, disp, vis_l, vis_r], dtype=np.float32)

    def _check_contacts(self) -> Tuple[bool, bool, bool, bool, bool]:
        """Return (is_grasped, fixed_touch, moving_touch, table_touch, jaw_table_touch) from MuJoCo contacts."""
        fixed_touch = False
        moving_touch = False
        table_touch = False
        jaw_table_touch = False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self._cube_gid and g2 == self._fixed_jaw_gid) or (
                g2 == self._cube_gid and g1 == self._fixed_jaw_gid
            ):
                fixed_touch = True
            elif (g1 == self._cube_gid and g2 == self._moving_jaw_gid) or (
                g2 == self._cube_gid and g1 == self._moving_jaw_gid
            ):
                moving_touch = True
            elif (g1 == self._table_gid and g2 in self._robot_table_gids) or (
                g2 == self._table_gid and g1 in self._robot_table_gids
            ):
                table_touch = True
            elif (g1 == self._table_gid and g2 in self._jaw_gids) or (
                g2 == self._table_gid and g1 in self._jaw_gids
            ):
                jaw_table_touch = True
        return (fixed_touch and moving_touch), fixed_touch, moving_touch, table_touch, jaw_table_touch

    def _check_in_box(self) -> bool:
        cube_pos = self.data.site_xpos[self._cube_sid]
        box_pos = self.data.site_xpos[self._box_sid]
        in_xy = abs(float(cube_pos[0] - box_pos[0])) < 0.042 and abs(float(cube_pos[1] - box_pos[1])) < 0.042
        in_z = 0.004 <= float(cube_pos[2]) <= 0.040
        return bool(in_xy and in_z)

    def _get_obs(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        qpos = self.data.qpos[self._qadr].astype(np.float32)
        qvel = (self.data.qvel[self._vadr] * 0.2).astype(np.float32)
        pinch_pos = self.data.site_xpos[self._pinch_sid].astype(np.float32)

        cube_pos = self.data.site_xpos[self._cube_sid]
        box_pos = self.data.site_xpos[self._box_sid]

        stereo_cube = self._compute_stereo_target(cube_pos, self._last_cube_uv)
        stereo_box = self._compute_stereo_target(box_pos, self._last_box_uv)

        is_grasped, fixed_touch, moving_touch, table_touch, jaw_table_touch = self._check_contacts()
        is_in_box = self._check_in_box()

        grip_norm = float(
            (qpos[5] - self._ctrl_low[5]) / max(self._ctrl_high[5] - self._ctrl_low[5], 1e-6)
        )
        # Motor tracking error (target - actual) acts as a real-robot proxy for grasp load/resistance
        gripper_err = float(self.data.ctrl[self._act_ids[5]] - qpos[5])
        time_rem = float(1.0 - self._step_count / max(self.max_episode_steps, 1))
        real_meta = np.array([grip_norm, gripper_err, time_rem], dtype=np.float32)

        obs = np.concatenate([qpos, qvel, pinch_pos, stereo_cube, stereo_box, real_meta], axis=0)
        meta = {
            "is_grasped": is_grasped,
            "fixed_touch": fixed_touch,
            "moving_touch": moving_touch,
            "table_touch": table_touch,
            "jaw_table_touch": jaw_table_touch,
            "is_in_box": is_in_box,
            "cube_z": float(cube_pos[2]),
            "gripper_err": gripper_err,
            "dist_pinch_cube": float(np.linalg.norm(pinch_pos - cube_pos)),
            "dist_cube_box": float(np.linalg.norm(cube_pos - box_pos)),
        }
        return obs, meta

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        self._step_count = 0
        self._last_cube_uv = np.zeros(4, dtype=np.float64)
        self._last_box_uv = np.zeros(4, dtype=np.float64)
        self._prev_action = np.zeros(6, dtype=np.float32)
        self._got_grasp_bonus = False
        self._got_lift_bonus = False
        self._got_over_box_bonus = False
        self._carry_armed = False

        # Mixed-state curriculum: occasionally start already holding the cube in mid-air
        if self.curriculum_grasp_prob > 0.0 and float(self.np_random.random()) < self.curriculum_grasp_prob:
            pan = float(self.np_random.uniform(-0.25, 0.25))
            lift_pose = np.array(
                [pan, np.radians(-50.0), np.radians(20.0), np.radians(70.0), 0.0, np.radians(14.0)],
                dtype=np.float64,
            )
            self.data.qpos[self._qadr] = lift_pose
            self.data.qvel[self._vadr] = 0.0
            self.data.ctrl[self._act_ids] = lift_pose
            self.data.ctrl[self._act_ids[5]] = np.radians(2.0)
            mujoco.mj_forward(self.model, self.data)

            pinch_pos = self.data.site_xpos[self._pinch_sid].copy()
            self.data.qpos[self._cube_qadr : self._cube_qadr + 3] = pinch_pos
            self.data.qvel[self._cube_vadr :] = 0.0
            for _ in range(10):
                mujoco.mj_step(self.model, self.data)
            self._got_grasp_bonus = True
        else:
            self.data.qpos[self._qadr] = OBSERVATION_POSE
            self.data.qvel[self._vadr] = 0.0
            self.data.ctrl[self._act_ids] = OBSERVATION_POSE

            # Spawn red cube randomly in front workspace (clear of left black box)
            x0 = float(self.np_random.uniform(0.24, 0.34))
            y0 = float(self.np_random.uniform(-0.10, 0.08))
            yaw = float(self.np_random.uniform(-np.pi / 4, np.pi / 4))
            self.data.qpos[self._cube_qadr : self._cube_qadr + 3] = np.array([x0, y0, 0.015])
            self.data.qpos[self._cube_qadr + 3 : self._cube_qadr + 7] = np.array(
                [np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)]
            )
            self.data.qvel[self._cube_vadr :] = 0.0
            mujoco.mj_forward(self.model, self.data)

        obs, meta = self._get_obs()
        cube_pos = self.data.site_xpos[self._cube_sid]
        pinch_pos = self.data.site_xpos[self._pinch_sid]
        box_pos = self.data.site_xpos[self._box_sid]
        transport_goal = np.array([box_pos[0], box_pos[1], self.TRANSPORT_GOAL_Z], dtype=np.float64)
        self._prev_dist_pinch_cube = meta["dist_pinch_cube"]
        self._prev_cube_z = min(float(cube_pos[2]), float(pinch_pos[2]))
        self._prev_dist_cube_box = float(np.linalg.norm(cube_pos - transport_goal))
        self._min_release_z = self.RELEASE_Z
        return obs, meta

    # ---- Reward design constants (see _compute_reward docstring for the proof sketch) ----
    RELEASE_Z = 0.10          # Stage 4 release window: cube centre must be <= 10 cm (box walls top at 3.2 cm)
    TRANSPORT_GOAL_Z = 0.08   # Stage 3 3D goal height above box centre (lies inside the release window)
    STAGE4_MAX_STEP = 2.35    # upper bound of Stage 4 per-step r_stage (1.50 + 0.40 + 0.30 + 0.15)
    SUCCESS_BASE = 300.0
    SUCCESS_PER_STEP = 2.60   # must exceed STAGE4_MAX_STEP so terminating beats any hover stream
    DROP_PENALTY = -10.0

    def _compute_reward(self, action: np.ndarray, obs: np.ndarray, meta: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """Sim-to-Real friendly 5-stage phase-gated reward (v2: z-gated release window).

        Monotone per-step stage levels (holding action a5<0 in S2/S3, progress terms excluded):
          S1 <= 0.28 < S2 in [0.40, 0.70] < S3 in [0.75, 1.32] < S4 in [1.35, 2.35]
        Hover-proof terminal bonus: success = 300 + 2.6 * remaining_steps.
          Delaying success by one step changes return by
            r4 + g*(B + c(R-1)) - (B + cR) = r4 - g*c - (1-g)(B + cR) < 0
          for g=1 (needs c > r4max = 2.35) and g=0.99 (2.35 - 2.574 - 0.01*B < 0).
          Infinite discounted hover value 2.35/(1-0.99) = 235 < 300 = minimum success bonus.
        Progress terms are clipped differences of a state potential (telescoping); the descent
        potential uses z clamped to the release window, so releasing high cannot farm it.
        """
        pinch_pos = self.data.site_xpos[self._pinch_sid]
        cube_pos = self.data.site_xpos[self._cube_sid]
        box_pos = self.data.site_xpos[self._box_sid]
        transport_goal = np.array([box_pos[0], box_pos[1], self.TRANSPORT_GOAL_Z], dtype=np.float64)

        dist_pinch_cube = meta["dist_pinch_cube"]
        cube_z = float(cube_pos[2])
        lift_z = min(cube_z, float(pinch_pos[2]))
        release_z = min(cube_z, self.RELEASE_Z)
        dist_cube_box_goal = float(np.linalg.norm(cube_pos - transport_goal))
        grip_norm = float(obs[29])
        cube_vis_both = float(obs[20] * obs[21])
        box_vis_both = float(obs[27] * obs[28])
        is_grasped = bool(meta["is_grasped"])
        is_in_box = bool(meta["is_in_box"])
        cube_in_box_xy = abs(float(cube_pos[0] - box_pos[0])) < 0.042 and abs(float(cube_pos[1] - box_pos[1])) < 0.042
        # v2: Stage 4 requires the cube to be inside the low release window, not just over the box in XY.
        # A grasped cube high above the box stays in Stage 3, whose 3D goal (z=0.08) keeps pulling it down.
        over_box_low = bool(cube_in_box_xy and cube_z <= self.RELEASE_Z)

        is_success = bool(is_in_box and not is_grasped)
        stage = 0
        r_stage = 0.0
        r_hold = 0.10 if float(action[5]) < 0.0 else -0.25

        if is_success:
            stage = 5
            r_stage = self.SUCCESS_BASE + self.SUCCESS_PER_STEP * float(self.max_episode_steps - self._step_count)
        elif over_box_low:
            # Stage 4: Inside release window above box -> lower & open gripper to release cube
            stage = 4
            descent_frac = float(np.clip((self.RELEASE_Z - cube_z) / (self.RELEASE_Z - 0.017), 0.0, 1.0))
            new_min_z = min(self._min_release_z, release_z)
            d_desc_prog = float(np.clip(self._min_release_z - new_min_z, 0.0, 0.08))
            self._min_release_z = new_min_z
            r_release = 0.30 * grip_norm + (0.15 if float(action[5]) > 0.0 else -0.15)
            r_stage = 1.50 + 0.40 * descent_frac + 25.0 * d_desc_prog + r_release
        elif is_grasped and lift_z >= 0.045:
            # Stage 3: Both cube and gripper lifted -> transport to 3D goal above box (incl. descent)
            stage = 3
            d_box_prog = float(np.clip(self._prev_dist_cube_box - dist_cube_box_goal, -0.08, 0.08))
            r_stage = (
                0.65
                + 40.0 * d_box_prog
                + 0.30 * float(np.exp(-4.0 * dist_cube_box_goal))
                + 0.25 * float(np.exp(-15.0 * dist_cube_box_goal))
                + 0.02 * box_vis_both
                + r_hold
            )
        elif is_grasped:
            # Stage 2: Grasped -> lift both gripper and cube upward off the table
            stage = 2
            d_lift_prog = float(np.clip(lift_z - self._prev_cube_z, -0.08, 0.08))
            r_stage = (
                0.30
                + 35.0 * d_lift_prog
                + 0.30 * float(np.clip((lift_z - 0.015) / 0.030, 0.0, 1.0))
                + r_hold
            )
        else:
            # Stage 1: Pre-Grasp -> approach cube with ready aperture (~0.5), then close within 3cm
            stage = 1
            d_app_prog = float(np.clip(self._prev_dist_pinch_cube - dist_pinch_cube, -0.08, 0.08))
            r_approach = (
                0.02 * float(np.exp(-5.0 * dist_pinch_cube))
                + 0.08 * float(np.exp(-25.0 * dist_pinch_cube))
                + 15.0 * d_app_prog
            )
            if dist_pinch_cube > 0.030:
                r_grip = 0.04 * float(np.exp(-8.0 * (grip_norm - 0.50) ** 2))
            else:
                r_grip = (
                    0.04
                    + 0.10 * (1.0 - grip_norm)
                    + (0.03 if float(action[5]) < 0.0 else -0.04)
                )
            r_stage = r_approach + r_grip + 0.01 * cube_vis_both

        # One-time milestone bonuses per episode (cannot be farmed by hovering)
        r_milestone = 0.0
        if is_grasped and not self._got_grasp_bonus:
            r_milestone += 10.0
            self._got_grasp_bonus = True
        if is_grasped and lift_z >= 0.045 and not self._got_lift_bonus:
            r_milestone += 20.0
            self._got_lift_bonus = True
        if over_box_low and not self._got_over_box_bonus:
            r_milestone += 25.0
            self._got_over_box_bonus = True

        # v2: one-shot drop penalty when a lifted cube is lost outside the box and lands on the table.
        # Armed again only by a new lift, so it is a pure penalty (no positive term can be farmed).
        if stage == 3:
            self._carry_armed = True
        r_drop = 0.0
        if self._carry_armed and not is_grasped and not cube_in_box_xy and cube_z < 0.025:
            r_drop = self.DROP_PENALTY
            self._carry_armed = False

        # Sim-to-Real safety & smoothness penalties
        r_smooth = -0.03 * float(np.sum((action - self._prev_action) ** 2))
        r_table = -0.5 if meta["table_touch"] else 0.0
        arm_err = self.data.ctrl[self._act_ids[:5]] - self.data.qpos[self._qadr[:5]]
        r_effort = max(-0.20, -0.01 * float(np.sum(arm_err ** 2)))

        total_reward = float(r_stage + r_milestone + r_drop + r_smooth + r_table + r_effort)

        self._prev_dist_pinch_cube = dist_pinch_cube
        self._prev_cube_z = lift_z
        self._prev_dist_cube_box = dist_cube_box_goal
        self._prev_action = action.copy()

        reward_info = {
            "stage": stage,
            "is_success": is_success,
            "r_stage": float(r_stage),
            "r_milestone": float(r_milestone),
            "r_drop": float(r_drop),
            "r_smooth": float(r_smooth),
            "r_table": float(r_table),
            "r_effort": float(r_effort),
            "r_total": total_reward,
        }
        return total_reward, reward_info

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._step_count += 1

        delta_q = action.astype(np.float64) * self.max_delta_rad
        new_ctrl = np.clip(self.data.ctrl[self._act_ids] + delta_q, self._ctrl_low, self._ctrl_high)
        self.data.ctrl[self._act_ids] = new_ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs, meta = self._get_obs()
        reward, rew_info = self._compute_reward(action, obs, meta)
        meta.update(rew_info)

        terminated = bool(rew_info["is_success"])
        truncated = bool(self._step_count >= self.max_episode_steps)

        return obs, reward, terminated, truncated, meta

    def render_camera(self, camera_name: str = "cam_overview") -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render().copy()

    def render(self):
        if self.render_mode == "rgb_array":
            return self.render_camera("cam_overview")
        return None

    def set_curriculum_prob(self, prob: float) -> None:
        self.curriculum_grasp_prob = float(np.clip(prob, 0.0, 1.0))

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

